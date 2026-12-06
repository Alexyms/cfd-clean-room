"""Prompt 107's planted defects: each applied alone to a copy of the tree, its tests run.

    python docs/reports/probe107/plants107.py check
    python docs/reports/probe107/plants107.py run [--device | --no-device] [--only NAME ...]

Run under WSL2 with the Linux environment and the installed ``_cfdcore`` (the
branch's; no plant edits ``core/``). ``check`` applies every plant to the
sources and reports one whose text is not found exactly once. ``run`` copies
the checkout's tracked files at HEAD (``git archive`` on Windows into
``results/builder107/head.tar``) to ``~/plants107/tree``, and for each plant
applies its edits to a fresh copy, runs its tests with pytest and records
whether they failed (the plant caught) into
``results/builder107/plants/<name>.json``. A plant's device tests (marked
``cuda``) run only with ``--device``, alone on the device; ``--no-device``
runs the rest, which may run beside other work.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tarfile
from dataclasses import dataclass, field
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RESULTS = ROOT / "results" / "builder107" / "plants"
HEAD_TAR = ROOT / "results" / "builder107" / "head.tar"
SCRATCH = Path.home() / "plants107"
PYTHON = Path.home() / ".venvs" / "cfd_clean_room" / "bin" / "python"


@dataclass(frozen=True)
class Plant:
    """A defect: its edits (file, old text, new text) and the tests that should fail."""

    name: str
    what: str
    edits: tuple[tuple[str, str, str], ...]
    tests: tuple[str, ...]
    device: bool = False
    extra: tuple[str, ...] = field(default_factory=tuple)


PLANTS: tuple[Plant, ...] = (
    Plant(
        "chunk_reads_a_step_twice",
        "the monitor's update over a chunk reads its first step's readings twice "
        "(and its last not at all)",
        (
            (
                "src/monitor.py",
                "        above = sums >= self._thresholds[None, :, None]\n",
                "        sums = np.concatenate((sums[:1], sums[:-1]))\n"
                "        above = sums >= self._thresholds[None, :, None]\n",
            ),
        ),
        (
            "tests/test_monitor.py::TestUpdateFromChunk",
            "tests/test_core_backend.py::test_the_monitor_on_the_readings_is_the_monitor_on_the_fields",
        ),
    ),
    Plant(
        "flush_slab_one_row_short",
        "the core's flush writes each slab of readings one row short",
        (
            (
                "src/core_backend.py",
                "            shape = (-1, *self.monitor.thresholds.shape, len(self.names))\n",
                "            shape = (-1, *self.monitor.thresholds.shape, len(self.names))\n"
                "            pending = [\n"
                "                row if np.ndim(row[0]) == 0 else tuple(x[:-1] for x in row)\n"
                "                for row in pending\n"
                "            ]\n",
            ),
        ),
        ("tests/test_host_work.py::test_the_slabs_are_written_as_the_rows_are",),
    ),
    Plant(
        "sweep_slab_one_row_short",
        "a chunk's sweep counts joined one row short",
        (
            (
                "src/core_backend.py",
                '            (steps, np.array(result["sweeps"]), ~np.asarray(result["converged"]))\n',
                "            (\n"
                "                steps[:-1],\n"
                '                np.array(result["sweeps"])[:-1],\n'
                '                ~np.asarray(result["converged"])[:-1],\n'
                "            )\n",
            ),
        ),
        (
            "tests/test_core_backend.py::test_the_cores_sweep_counts_are_the_references",
            "tests/test_core_backend.py::test_a_core_restart_carries_the_sweep_counts",
        ),
    ),
    Plant(
        "peak_at_last_largest",
        "an alert open through a chunk takes its peak at the last step of the "
        "chunk's largest reading",
        (
            (
                "src/monitor.py",
                "                    r = int(np.argmax(values))\n",
                "                    r = len(values) - 1 - int(np.argmax(values[::-1]))\n",
            ),
        ),
        ("tests/test_monitor.py::TestUpdateFromChunk",),
    ),
    Plant(
        "writer_error_lost",
        "a failed write on the writer's thread is dropped, and the march goes on",
        (
            (
                "src/core_backend.py",
                "                    # Kept for the march's thread, which raises it.\n"
                "                    self._error = error\n",
                "                    # Kept for the march's thread, which raises it.\n"
                "                    del error\n",
            ),
        ),
        ("tests/test_host_work.py::TestWriter",),
    ),
    Plant(
        "fields_read_by_the_writer",
        "the frame's class fields read on the writer's thread, after the device "
        "has gone on to the next chunk (the dependency the overlap keeps)",
        (
            (
                "src/core_backend.py",
                "            fields = unstacked(core.class_fields())\n"
                "            states = tracker_states(core, self.arrival, self.tracker)\n",
                "            states = tracker_states(core, self.arrival, self.tracker)\n",
            ),
            (
                "src/core_backend.py",
                "        assert fields is not None and states is not None\n",
                "        if fields is None:\n"
                "            fields = unstacked(self.core.class_fields())\n"
                "        assert fields is not None and states is not None\n",
            ),
        ),
        (
            "tests/test_core_backend.py::test_a_cuda_run_is_the_core_run_but_for_its_backend_and_stages",
            "tests/test_core_backend.py::test_a_cuda_run_with_two_flow_states_is_the_core_run",
        ),
        device=True,
    ),
    Plant(
        "lock_after_the_device",
        "the runner's child takes the lock after the run has opened the device",
        (
            (
                "scripts/run_scenario.py",
                "            lock = device_lock.hold_for_device(say=say)\n"
                "            inject_from_switch()\n",
                "            inject_from_switch()\n",
            ),
            (
                "scripts/run_scenario.py",
                "            provenance=Provenance.here(commit(), args.concurrent),\n"
                "        )\n"
                "    except (FlowNotConvergedError,",
                "            provenance=Provenance.here(commit(), args.concurrent),\n"
                "        )\n"
                "        if config.backend == CUDA_BACKEND:\n"
                "            lock = device_lock.hold_for_device(say=say)\n"
                "    except (FlowNotConvergedError,",
            ),
        ),
        ("tests/test_device_safeguards.py::TestTheOrder",),
    ),
    Plant(
        "harness_lock_after_the_cases",
        "the harness takes the lock after its cases have run",
        (
            (
                "scripts/benchmark.py",
                "    try:\n        _run_cases(args)\n",
                "    if lock is not None:\n"
                "        lock.release()\n"
                "    _run_cases(args)\n"
                "    lock = (\n"
                "        device_lock.hold_for_device(say=_say)\n"
                "        if args.backend == CUDA_BACKEND\n"
                "        else None\n"
                "    )\n"
                "    try:\n        pass\n",
            ),
        ),
        ("tests/test_device_safeguards.py::TestTheOrder",),
    ),
    Plant(
        "resume_from_the_checkpoint_before",
        "the runner resumes from the checkpoint the failed attempt started from, "
        "not the last one it wrote",
        (
            (
                "scripts/run_scenario.py",
                "            code = subprocess.run(\n",
                "            checkpoint_file = RunFile(path).checkpoint_path\n"
                "            kept = (\n"
                "                checkpoint_file.read_bytes() if checkpoint_file.exists() else None\n"
                "            )\n"
                "            code = subprocess.run(\n",
            ),
            (
                "scripts/run_scenario.py",
                "            if holds_config(path):\n                where, step = resume_point(path)\n",
                "            if kept is None:\n"
                "                checkpoint_file.unlink(missing_ok=True)\n"
                "            else:\n"
                "                checkpoint_file.write_bytes(kept)\n"
                "            if holds_config(path):\n                where, step = resume_point(path)\n",
            ),
        ),
        (
            "tests/test_run_scenario_resume.py::test_a_death_is_resumed_from_the_marchs_checkpoint_and_recorded",
            "tests/test_device_safeguards.py::TestTheResume::test_a_run_resumed_after_719_is_the_uninterrupted_run",
        ),
        device=True,
    ),
    Plant(
        "resume_record_not_allowed",
        "the comparator's allowed list leaves out the resume record",
        (
            (
                "scripts/compare_runs.py",
                "RUN_RECORD_ATTRS: tuple[str, ...] = (DEVICE_STAGES_ATTR, DEVICE_RESUMES_ATTR)\n",
                "RUN_RECORD_ATTRS: tuple[str, ...] = (DEVICE_STAGES_ATTR,)\n",
            ),
        ),
        (
            "tests/test_device_safeguards.py::TestTheResume::test_a_run_resumed_after_719_is_the_uninterrupted_run",
        ),
        device=True,
    ),
    Plant(
        "second_death_resumed",
        "a second death at one step is resumed again",
        (
            (
                "scripts/run_scenario.py",
                '            again = any(d["place"] == death["place"] for d in deaths)\n',
                "            again = False\n",
            ),
        ),
        (
            "tests/test_run_scenario_resume.py::test_a_second_death_at_one_place_ends_the_run",
            "tests/test_device_safeguards.py::TestTheResume::test_a_second_death_at_one_place_ends_the_run",
        ),
        device=True,
    ),
    Plant(
        "third_resume",
        "a third death resumed: the limit of two resumes read as three",
        (("scripts/run_scenario.py", "MAX_RESUMES = 2\n", "MAX_RESUMES = 3\n"),),
        (
            "tests/test_run_scenario_resume.py::test_a_third_death_ends_the_run_after_two_resumes",
            "tests/test_device_safeguards.py::TestTheResume::test_a_death_at_every_attempt_ends_the_run_after_two_resumes",
        ),
        device=True,
    ),
    Plant(
        "other_error_resumed",
        "any device error resumed, not 719 alone",
        (
            (
                "scripts/run_scenario.py",
                "            and core_backend.device_error_number(err) == core_backend.DEVICE_LOST_ERROR\n",
                "            and core_backend.device_error_number(err) is not None\n",
            ),
        ),
        (
            "tests/test_run_scenario_resume.py::test_another_device_error_is_not_recorded_or_resumed",
            "tests/test_device_safeguards.py::TestTheResume::test_another_error_is_not_resumed",
        ),
        device=True,
    ),
    Plant(
        "c_frame_not_at_hold",
        "a chunk that ends at the hold is not the run's last: no frame or checkpoint for the hold's step",
        (
            (
                "src/core_backend.py",
                "        last = held or (last_plan and core.remaining == 0)\n",
                "        last = last_plan and core.remaining == 0\n",
            ),
        ),
        (
            "tests/test_core_backend.py::test_a_core_run_that_holds_writes_the_hold_as_the_row_path_does",
            "tests/test_core_backend.py::test_a_cuda_run_that_holds_writes_the_hold_as_the_row_path_does",
        ),
        device=True,
    ),
    Plant(
        "c_checkpoint_not_at_last",
        "the chunk path writes no checkpoint at the run's last step off the cadence",
        (
            (
                "src/core_backend.py",
                (
                    "\n"
                    "        checkpoint = cadence is not None and (step % cadence == 0 or last)\n"
                    "        fields = states = None\n"
                ),
                (
                    "\n"
                    "        checkpoint = cadence is not None and step % cadence == 0\n"
                    "        fields = states = None\n"
                ),
            ),
        ),
        (
            "tests/test_core_backend.py::test_the_batched_march_checkpoints_the_runs_last_step_off_its_cadence",
        ),
    ),
    Plant(
        "c_alerts_not_logged",
        "the chunk path does not log an opened alert",
        (
            (
                "src/core_backend.py",
                (
                    "                if alerts:\n"
                    "                    self.noted(alerts, int(steps[r]), float(times[r]), [])\n"
                ),
                ("                if alerts:\n                    pass\n"),
            ),
        ),
        (
            "tests/test_core_backend.py::test_the_batched_march_logs_the_alerts_it_opens_as_the_row_path_does",
        ),
    ),
    Plant(
        "m_threshold_gt",
        "the chunk's alerts open above the threshold, not at it",
        (
            (
                "src/monitor.py",
                "        above = sums >= self._thresholds[None, :, None]\n",
                "        above = sums > self._thresholds[None, :, None]\n",
            ),
        ),
        (
            "tests/test_monitor.py::TestUpdateFromChunk::test_a_reading_equal_to_its_threshold_is_above_it",
        ),
    ),
    Plant(
        "m_refusal_time_finite_dropped",
        "a time not finite inside a chunk is not refused by the finiteness rule",
        (
            (
                "src/monitor.py",
                "            | ~np.isfinite(times)\n",
                "",
            ),
        ),
        (
            "tests/test_monitor.py::TestUpdateFromChunk::test_a_refused_row_stops_the_chunk_where_row_by_row_it_stops",
        ),
    ),
    Plant(
        "f_self_compare",
        "file_differences compares the first file with itself",
        (
            (
                "scripts/compare_runs.py",
                "    (fd, fa), (sd, sa) = _file_records(first), _file_records(second)\n",
                "    (fd, fa), (sd, sa) = _file_records(first), _file_records(first)\n",
            ),
        ),
        (
            "tests/test_compare_runs.py::test_file_differences_lists_each_change_where_it_belongs",
        ),
    ),
    Plant(
        "f_dataset_bytes_not_read",
        "file_differences compares a dataset's dtype, shape and byte count, not its bytes",
        (
            (
                "scripts/compare_runs.py",
                "            datasets[name] = (node.dtype.str, node.shape, raw)\n",
                "            datasets[name] = (node.dtype.str, node.shape, len(raw))\n",
            ),
        ),
        (
            "tests/test_compare_runs.py::test_file_differences_lists_each_change_where_it_belongs",
        ),
    ),
    Plant(
        "f_dataset_dtype_not_read",
        "file_differences does not compare a dataset's dtype",
        (
            (
                "scripts/compare_runs.py",
                "            datasets[name] = (node.dtype.str, node.shape, raw)\n",
                "            datasets[name] = (node.shape, raw)\n",
            ),
        ),
        (
            "tests/test_compare_runs.py::test_file_differences_lists_each_change_where_it_belongs",
        ),
    ),
    Plant(
        "f_attributes_all_measured",
        "file_differences counts every differing attribute as measured",
        (
            (
                "scripts/compare_runs.py",
                "            if (name == CONFIG and key in PROVENANCE_ATTRS) or (\n",
                "            if True or (name == CONFIG and key in PROVENANCE_ATTRS) or (\n",
            ),
        ),
        (
            "tests/test_compare_runs.py::test_file_differences_lists_each_change_where_it_belongs",
        ),
    ),
    Plant(
        "f_any_config_attr_allowed",
        "file_differences allows any differing attribute of /config",
        (
            (
                "scripts/compare_runs.py",
                "            elif name == CONFIG and key in RUN_RECORD_ATTRS:\n",
                "            elif name == CONFIG:\n",
            ),
        ),
        (
            "tests/test_compare_runs.py::test_file_differences_lists_each_change_where_it_belongs",
        ),
    ),
    Plant(
        "f_flow_attrs_all_measured",
        "file_differences counts every differing attribute under flow/ as measured",
        (
            (
                "scripts/compare_runs.py",
                '                and (key in TIMING_ATTRS or name.endswith("/stage_seconds"))\n',
                "                and True\n",
            ),
        ),
        (
            "tests/test_compare_runs.py::test_file_differences_lists_each_change_where_it_belongs",
        ),
    ),
    Plant(
        "f_missing_datasets_ignored",
        "files that hold different datasets are equal",
        (
            (
                "scripts/compare_runs.py",
                "            self.only_first or self.only_second or self.datasets or self.attributes\n",
                "            self.datasets or self.attributes\n",
            ),
        ),
        (
            "tests/test_compare_runs.py::test_file_differences_lists_each_change_where_it_belongs",
        ),
    ),
    Plant(
        "f_attributes_ignored",
        "files whose attributes differ are equal",
        (
            (
                "scripts/compare_runs.py",
                "            self.only_first or self.only_second or self.datasets or self.attributes\n",
                "            self.only_first or self.only_second or self.datasets\n",
            ),
        ),
        (
            "tests/test_compare_runs.py::test_file_differences_lists_each_change_where_it_belongs",
        ),
    ),
    Plant(
        "l_no_exclusion",
        "the lock is always taken (no flock): two processes hold it at once",
        (
            (
                "src/device_lock.py",
                (
                    "    try:\n"
                    "        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)\n"
                    "    except BlockingIOError:\n"
                    "        return False\n"
                    "    return True\n"
                ),
                "    del fcntl\n    return True\n",
            ),
        ),
        (
            "tests/test_device_safeguards.py::TestTheLock::test_a_second_process_waits_for_the_lock_then_runs",
        ),
    ),
    Plant(
        "l_shared_lock",
        "the lock is a shared lock, which two processes hold at once",
        (
            (
                "src/device_lock.py",
                "        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)\n",
                "        fcntl.flock(handle.fileno(), fcntl.LOCK_SH | fcntl.LOCK_NB)\n",
            ),
        ),
        (
            "tests/test_device_safeguards.py::TestTheLock::test_a_second_process_waits_for_the_lock_then_runs",
        ),
    ),
    Plant(
        "l_lock_by_presence",
        "the lock is a file's presence, which outlives a holder that is killed",
        (
            (
                "src/device_lock.py",
                (
                    "    try:\n"
                    "        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)\n"
                    "    except BlockingIOError:\n"
                    "        return False\n"
                    "    return True\n"
                ),
                (
                    "    del fcntl\n"
                    "    try:\n"
                    '        os.close(os.open(str(handle.name) + ".held", os.O_CREAT | os.O_EXCL))\n'
                    "    except FileExistsError:\n"
                    "        return False\n"
                    "    return True\n"
                ),
            ),
            (
                "src/device_lock.py",
                "            self._handle.close()\n            self._handle = None\n",
                (
                    '            os.unlink(str(self._handle.name) + ".held")\n'
                    "            self._handle.close()\n            self._handle = None\n"
                ),
            ),
        ),
        (
            "tests/test_device_safeguards.py::TestTheLock::test_a_lock_is_freed_when_its_holder_is_killed",
        ),
    ),
    Plant(
        "l_wait_not_said",
        "a run that waits for the lock does not say so",
        (
            (
                "src/device_lock.py",
                "            if not waiting:\n                self._say(\n",
                "            if False:\n                self._say(\n",
            ),
        ),
        (
            "tests/test_device_safeguards.py::TestTheLock::test_a_second_process_waits_for_the_lock_then_runs",
        ),
    ),
    Plant(
        "l_child_takes_its_own",
        "the runner's child ignores the lock handed down and takes a lock of its own, which waits for its parent's",
        (
            (
                "src/device_lock.py",
                "    if inherited_fd() is not None:\n        return None\n    lock = DeviceLock(say=say)\n",
                "    lock = DeviceLock(say=say)\n",
            ),
        ),
        (
            "tests/test_device_safeguards.py::TestTheLock::test_a_lock_handed_to_a_child_is_held_through_its_file",
        ),
    ),
    Plant(
        "l_child_takes_none",
        "the runner's child takes no lock and ignores the one handed down",
        (
            (
                "src/device_lock.py",
                (
                    "    if inherited_fd() is not None:\n"
                    "        return None\n"
                    "    lock = DeviceLock(say=say)\n"
                    "    lock.acquire()\n"
                    "    return lock\n"
                ),
                "    return None\n",
            ),
        ),
        ("tests/test_device_safeguards.py",),
    ),
    Plant(
        "l_inherited_file_not_checked",
        "an inherited descriptor is taken as the lock without asking whether it is the lock's file",
        (
            (
                "src/device_lock.py",
                (
                    "    if named is None or (opened.st_dev, opened.st_ino) != (\n"
                    "        named.st_dev,\n"
                    "        named.st_ino,\n"
                    "    ):\n"
                    "        raise ValueError(\n"
                    '            f"{INHERITED_FD_ENV}={text!r} is not the lock file {lock_path()}"\n'
                    "        )\n"
                ),
                "    del named\n",
            ),
        ),
        ("tests/test_device_safeguards.py::TestTheInheritedFile",),
    ),
    Plant(
        "l_inherited_not_held_not_checked",
        "an inherited descriptor of the lock's file is taken as held without asking the file's lock",
        (
            (
                "src/device_lock.py",
                (
                    "            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)\n"
                    "        except BlockingIOError as error:\n"
                ),
                "            del fcntl\n        except BlockingIOError as error:\n",
            ),
        ),
        ("tests/test_device_safeguards.py::TestTheInheritedFile",),
    ),
    Plant(
        "r_record_not_written_after_child",
        "the runner does not write the resume record again after a child ends",
        (
            (
                "scripts/run_scenario.py",
                (
                    "            if resumes and holds_config(path):\n"
                    "                RunFile(path).write_device_resumes(resumes)\n"
                    "            if code != EXIT_DEVICE_LOST or not record.exists():\n"
                ),
                "            if code != EXIT_DEVICE_LOST or not record.exists():\n",
            ),
        ),
        (
            "tests/test_run_scenario_resume.py::test_a_death_before_the_file_holds_its_configuration_starts_the_run_again",
        ),
    ),
    Plant(
        "r_flows_from_resumed",
        "a run given --flows-from is resumed, without the kept flow states",
        (
            (
                "scripts/run_scenario.py",
                (
                    "            elif args.flows_from is not None:\n"
                    '                why = "a run given --flows-from is not resumed"\n'
                ),
                "",
            ),
        ),
        (
            "tests/test_run_scenario_resume.py::test_a_death_in_a_run_given_flows_from_ends_it",
        ),
    ),
    Plant(
        "r_stale_file_kept",
        "a run file that holds no configuration is kept when the run starts again",
        (
            (
                "scripts/run_scenario.py",
                (
                    "                for stale in (path, RunFile(path).checkpoint_path):\n"
                    "                    stale.unlink(missing_ok=True)\n"
                ),
                "                pass\n",
            ),
        ),
        (
            "tests/test_run_scenario_resume.py::test_a_death_before_the_file_holds_its_configuration_starts_the_run_again",
        ),
    ),
    Plant(
        "r_exit_without_record_resumed",
        "a child that exits with status 3 and no death record is resumed",
        (
            (
                "scripts/run_scenario.py",
                "            if code != EXIT_DEVICE_LOST or not record.exists():\n",
                "            if code != EXIT_DEVICE_LOST:\n",
            ),
        ),
        (
            "tests/test_run_scenario_resume.py::test_any_other_end_of_the_child_is_the_runs_end",
        ),
    ),
    Plant(
        "r_fault_step_bool_accepted",
        "the test-only fault accepts a bool as its step",
        (
            (
                "src/core_backend.py",
                "    if isinstance(step, bool) or not isinstance(step, int) or step < 1:\n",
                "    if not isinstance(step, int) or step < 1:\n",
            ),
        ),
        (
            "tests/test_run_scenario_resume.py::test_the_test_only_fault_refuses_what_is_not_a_step_and_an_error",
        ),
    ),
    Plant(
        "r_stale_steady_checkpoint_named",
        "the resume names the steady checkpoint of a flow state the file already holds, "
        "which a restart does not continue from",
        (
            (
                "scripts/run_scenario.py",
                (
                    "    if key in stored.flow_fingerprints():\n"
                    "        return MARCH_START, 0\n"
                ),
                "",
            ),
        ),
        (
            "tests/test_run_scenario_resume.py::TestResumePoint",
            "tests/test_run_scenario_resume.py::test_a_death_in_the_march_after_a_flow_solve_resumes_from_the_marchs_start",
        ),
    ),
    Plant(
        "r_steady_checkpoint_not_read",
        "the resume never names a steady checkpoint: a death in a flow solve resumes from the march's start",
        (
            (
                "scripts/run_scenario.py",
                (
                    "    try:\n"
                    "        key, steady = stored.read_steady_checkpoint()\n"
                    "    except KeyError:\n"
                    "        return MARCH_START, 0\n"
                ),
                "    return MARCH_START, 0\n    key, steady = stored.read_steady_checkpoint()\n",
            ),
        ),
        (
            "tests/test_run_scenario_resume.py::TestResumePoint",
            "tests/test_run_scenario_resume.py::test_a_death_in_the_flow_solve_resumes_from_its_steady_checkpoint",
        ),
    ),
    Plant(
        "r_resumes_overwritten",
        "a later restart that dies again overwrites the resumes the file records",
        (
            (
                "scripts/run_scenario.py",
                (
                    "    resumes: list[dict] = (\n"
                    "        RunFile(path).read_device_resumes()\n"
                    "        if args.restart is not None and holds_config(path)\n"
                    "        else []\n"
                    "    )\n"
                ),
                "    resumes: list[dict] = []\n",
            ),
        ),
        (
            "tests/test_run_scenario_resume.py::test_a_later_restart_adds_to_the_resumes_the_file_records",
        ),
    ),
)


def _tree() -> Path:
    """HEAD's tracked files on the Linux file system, LF throughout."""
    base = SCRATCH / "head"
    if base.exists():
        shutil.rmtree(base)
    base.mkdir(parents=True)
    with tarfile.open(HEAD_TAR) as tar:
        tar.extractall(base, filter="data")
    for path in base.rglob("*.py"):
        path.write_bytes(path.read_bytes().replace(b"\r\n", b"\n"))
    return base


def _apply(tree: Path, plant: Plant) -> list[str]:
    """Apply PLANT's edits to TREE; the edits whose text is not there exactly once."""
    missing = []
    for rel, old, new in plant.edits:
        path = tree / rel
        text = path.read_text(encoding="utf-8")
        if text.count(old) != 1:
            missing.append(f"{rel}: {text.count(old)} matches")
            continue
        path.write_text(text.replace(old, new), encoding="utf-8")
    return missing


def check() -> int:
    """Every plant applies to the checkout's sources exactly once."""
    bad = 0
    for plant in PLANTS:
        scratch = SCRATCH / "check"
        if scratch.exists():
            shutil.rmtree(scratch)
        for rel, _, _ in plant.edits:
            (scratch / rel).parent.mkdir(parents=True, exist_ok=True)
            source = (ROOT / rel).read_bytes().replace(b"\r\n", b"\n")
            (scratch / rel).write_bytes(source)
        missing = _apply(scratch, plant)
        print(plant.name, "applies" if not missing else f"DOES NOT APPLY {missing}")
        bad += bool(missing)
    return 1 if bad else 0


def run(device: bool | None, only: list[str] | None) -> int:
    """Each plant alone on a fresh copy of HEAD's tree, its tests run."""
    head = _tree()
    RESULTS.mkdir(parents=True, exist_ok=True)
    env = {
        **os.environ,
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "NPY_DISABLE_CPU_FEATURES": "X86_V4",
        "CFD_REQUIRE_CUDA": "1",
    }
    env.pop("PYTHONPATH", None)
    for plant in PLANTS:
        if only and plant.name not in only:
            continue
        if device is not None and plant.device != device:
            continue
        tree = SCRATCH / "tree"
        if tree.exists():
            shutil.rmtree(tree)
        shutil.copytree(head, tree)
        missing = _apply(tree, plant)
        record: dict = {"plant": plant.name, "what": plant.what, "missing": missing}
        if not missing:
            done = subprocess.run(
                [
                    str(PYTHON),
                    "-m",
                    "pytest",
                    *plant.tests,
                    "-q",
                    "-p",
                    "no:cacheprovider",
                    "--tb=line",
                    "-x",
                ],
                cwd=tree,
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            tail = done.stdout.strip().splitlines()[-12:]
            record.update(
                {
                    "tests": list(plant.tests),
                    "exit": done.returncode,
                    "caught": done.returncode == 1,
                    "summary": tail[-1] if tail else "",
                    "failures": [
                        x for x in tail if x.startswith(("E ", "/", "FAILED"))
                    ],
                }
            )
        (RESULTS / f"{plant.name}.json").write_text(
            json.dumps(record, indent=1) + "\n", encoding="utf-8"
        )
        print(
            plant.name, "caught" if record.get("caught") else "NOT CAUGHT", flush=True
        )
    return 0


def main(argv: list[str] | None = None) -> int:
    """Dispatch ``check`` and ``run``."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("check")
    p = sub.add_parser("run")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--device", dest="device", action="store_true", default=None)
    g.add_argument("--no-device", dest="device", action="store_false")
    p.add_argument("--only", nargs="*")
    args = parser.parse_args(argv)
    if args.command == "check":
        return check()
    return run(args.device, args.only)


if __name__ == "__main__":
    sys.exit(main())
