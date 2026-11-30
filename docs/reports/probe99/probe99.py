"""Prompt 99's probe: the sweep counts in the run file and the ``cuda`` key, end to end.

    python docs/reports/probe99/probe99.py configs
    python docs/reports/probe99/probe99.py run <side> <name>
    python docs/reports/probe99/probe99.py restart <side>
    python docs/reports/probe99/probe99.py product <variant>
    python docs/reports/probe99/probe99.py queue
    python docs/reports/probe99/probe99.py compare

Run under WSL2 with the Linux environment from the checkout's root, one BLAS
thread and NumPy's AVX-512 loops off, through ``results/builder99/py.sh``, with
``_cfdcore`` built with ``CFD_CORE_CUDA=ON`` (``results/builder99/build.sh``).
Every run file is written on the Linux file system (``~/scratch99/runs/``) and
copied into ``results/builder99/runs/<side>/`` when it ends (ADR-017 A), with the
script's output and a record of the run beside it.

- ``configs``: each run's scenario file under ``results/builder99/configs/<side>/``.
  The 80x30 files of ``reference`` and ``core`` are prompt 96's, copied byte for
  byte (``results/builder96/configs/<side>/``), so that their runs can be read
  against prompt 96's records; ``cuda``'s are the core's with ``solver.backend:
  cuda``. The restart's file on each side is the dust release checkpointing every
  1,000 steps (prompt 96's ``dust80_c1000`` on the core). The 320x120 dust release
  under ``core`` is prompt 97's file as it is (``results/builder97/configs/core/``)
  and with ``transport.diffusion_tol`` at prompt 97's variant's 9.9e-9.
- ``run``: one 80x30 scenario from rest through ``scripts/run_scenario.py``.
- ``restart``: the cadenced dust release on one side uninterrupted through the
  script; then again in this process, stopped by an exception from ``on_step``
  after step 1,500, and restarted from its checkpoint through the script.
- ``product``: the 320x120 dust release under ``core``, ``base`` from rest, or
  ``variant`` with its flow state from the base's file (``--flows-from``).
- ``queue``: every run not yet made, at most three processes at once (fewer with
  ``--processes``, while other solver processes run), a run that reads another's
  file after it.
- ``compare``: predictions (a) to (d) read from the records, into
  ``results/builder99/compare.json`` (``tables99.py`` reads it).
"""

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import h5py  # noqa: E402 -- the thread variables are set first
import numpy as np  # noqa: E402 -- the thread variables are set first
import yaml  # noqa: E402 -- the thread variables are set first

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import compare_runs  # noqa: E402 -- follows sys.path.insert

from src.config import SimConfig  # noqa: E402 -- follows sys.path.insert
from src.io_manager import RunFile  # noqa: E402 -- follows sys.path.insert

RESULTS = ROOT / "results" / "builder99"
CONFIGS = RESULTS / "configs"
RUNS = RESULTS / "runs"
LINUX_RUNS = Path.home() / "scratch99" / "runs"
B96 = ROOT / "results" / "builder96"
B97 = ROOT / "results" / "builder97"
PYTHON = Path.home() / ".venvs" / "cfd_clean_room" / "bin" / "python"
SCRIPT = ROOT / "scripts" / "run_scenario.py"
SIDES = ("reference", "core", "cuda")
SCENARIOS = ("clean80", "door80", "dust80", "breach80", "seal80")
RESTART = "dust80_c1000"
# The restart: the step after which the march is stopped (its checkpoint is at
# 1,000), as prompt 96's restart.
MARCH_STOP = 1500
PRODUCT = "dust_320x120"
VARIANT_TOL = 9.9e-9
MAX_PROCESSES = 3
POLL_SECONDS = 5.0
# What a run measures and does not compute, left out of every comparison of
# records: /config's provenance and a flow state's timings.
PROVENANCE_ATTRS = ("commit", "started", "machine", "concurrent")
TIMING_ATTRS = ("wall_seconds",)
SWEEPS_GROUP = "transport/sweeps"
# Prompt 97b's instrument: the reference's per-step counts on the same runs.
INSTRUMENT = {
    "base": B97 / "sweeps" / "dust_320x120.base.npz",
    "variant": B97 / "sweeps" / "dust_320x120.var.npz",
}
# T15 of docs/reports/probe97/tables97.md: the 320x120 pair's count per class.
T15_COUNTS = (1385, 1358, 1350, 1323, 652)


# ---------------------------------------------------------------------------
# The files


def config_path(side: str, name: str) -> Path:
    """A run's scenario file."""
    return CONFIGS / side / f"{name}.yaml"


def write_configs() -> None:
    """Every run's scenario file, each loaded once to refuse an invalid one now."""
    for side in ("reference", "core"):
        for name in SCENARIOS:
            target = config_path(side, name)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(B96 / "configs" / side / f"{name}.yaml", target)
    for name in SCENARIOS:
        raw = yaml.safe_load(config_path("core", name).read_text(encoding="utf-8"))
        raw["solver"]["backend"] = "cuda"
        _write(config_path("cuda", name), raw)
    # The restart's files: prompt 96's core file; the others the same on theirs.
    shutil.copyfile(
        B96 / "configs" / "core" / f"{RESTART}.yaml", config_path("core", RESTART)
    )
    core = yaml.safe_load(config_path("core", RESTART).read_text(encoding="utf-8"))
    for side in ("reference", "cuda"):
        raw = json.loads(json.dumps(core))
        if side == "reference":
            del raw["solver"]["backend"]
        else:
            raw["solver"]["backend"] = side
        _write(config_path(side, RESTART), raw)
    product = yaml.safe_load(
        (B97 / "configs" / "core" / f"{PRODUCT}.yaml").read_text(encoding="utf-8")
    )
    _write(config_path("product", "base"), product)
    variant = json.loads(json.dumps(product))
    variant.setdefault("transport", {})["diffusion_tol"] = VARIANT_TOL
    _write(config_path("product", "variant"), variant)
    for path in sorted(CONFIGS.rglob("*.yaml")):
        SimConfig(path)
        print("checked", path.relative_to(ROOT))


def _write(path: Path, raw: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")


def commit() -> str:
    """HEAD's hash read from the checkout's files (git runs on Windows only)."""
    head = (ROOT / ".git" / "HEAD").read_text().strip()
    if not head.startswith("ref: "):
        return head
    ref = ROOT / ".git" / head[5:]
    if ref.exists():
        return ref.read_text().strip()
    for line in (ROOT / ".git" / "packed-refs").read_text().splitlines():
        if line.endswith(head[5:]):
            return line.split()[0]
    return "unknown"


def environment() -> dict:
    """What the run's record says of its environment, the device included."""
    import _cfdcore
    from threadpoolctl import threadpool_info

    return {
        "commit": commit(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "NPY_DISABLE_CPU_FEATURES": os.environ.get("NPY_DISABLE_CPU_FEATURES"),
        "blas": [
            {k: d.get(k) for k in ("internal_api", "num_threads", "version")}
            for d in threadpool_info()
        ],
        "cfdcore": _cfdcore.__file__,
        "device": dict(_cfdcore.cuda_device()),
        "finished": datetime.now().isoformat(timespec="seconds"),
    }


def paths(side: str, name: str) -> tuple[Path, Path]:
    """The run file on the Linux file system and its copy's directory."""
    return LINUX_RUNS / side / f"{name}.h5", RUNS / side


def run_file(side: str, name: str) -> Path:
    """A run's copy in the checkout."""
    return RUNS / side / f"{name}.h5"


def fresh(path: Path) -> None:
    """Remove a run file and its checkpoint file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    for p in (path, path.with_name(path.stem + ".checkpoint.h5")):
        if p.exists():
            p.unlink()


def finish(path: Path, copy_to: Path, name: str, record: dict) -> None:
    """Copy the run file and its checkpoint into the checkout, with the run's record."""
    copy_to.mkdir(parents=True, exist_ok=True)
    for p in (path, path.with_name(path.stem + ".checkpoint.h5")):
        if p.exists():
            shutil.copy2(p, copy_to / p.name)
    (copy_to / f"{name}.json").write_text(
        json.dumps({**record, **environment()}, indent=1) + "\n", encoding="utf-8"
    )


def script(args: list[str], log: Path) -> tuple[int, float]:
    """``scripts/run_scenario.py`` in its own process, its output to LOG."""
    log.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    with log.open("w", encoding="utf-8") as out:
        done = subprocess.run(
            [str(PYTHON), "-u", str(SCRIPT), *args],
            cwd=ROOT,
            stdout=out,
            stderr=subprocess.STDOUT,
            env=os.environ.copy(),
            check=False,
        )
    return done.returncode, time.perf_counter() - started


# ---------------------------------------------------------------------------
# The runs


def run_side(side: str, name: str) -> None:
    """One 80x30 scenario from rest through the script, on one side."""
    path, copy_to = paths(side, name)
    fresh(path)
    log = copy_to / f"{name}.log"
    code, wall = script([str(config_path(side, name)), "--out", str(path)], log)
    finish(
        path,
        copy_to,
        name,
        {"name": name, "side": side, "exit": code, "wall_seconds": wall},
    )
    print(name, side, "exit", code, f"{wall:.1f} s")


class StopError(RuntimeError):
    """The crash the march's restart continues from."""


def restart(side: str) -> None:
    """The cadenced dust release uninterrupted, then stopped and restarted (prediction d)."""
    from src.time_integration import Provenance, run

    folder = f"restart_{side}"
    config = config_path(side, RESTART)
    whole, copy_to = paths(folder, RESTART)
    fresh(whole)
    code, wall = script([str(config), "--out", str(whole)], copy_to / f"{RESTART}.log")
    finish(whole, copy_to, RESTART, {"side": side, "exit": code, "wall_seconds": wall})
    cut, _ = paths(folder, f"{RESTART}_restart")
    fresh(cut)

    def stop(step: object) -> None:
        if step.step == MARCH_STOP:
            raise StopError(f"stopped after step {MARCH_STOP}")

    try:
        run(SimConfig(config), cut, on_step=stop, provenance=Provenance.here(commit()))
    except StopError as stopped:
        print(stopped)
    else:
        raise SystemExit("the run was not stopped")
    checkpoint = int(RunFile(cut).read_checkpoint().step)
    log = copy_to / f"{RESTART}_restart.log"
    code, wall = script([str(config), "--restart", str(cut)], log)
    record = {
        "side": side,
        "exit": code,
        "wall_seconds": wall,
        "stopped_after": MARCH_STOP,
        "checkpoint_step": checkpoint,
    }
    finish(cut, copy_to, f"{RESTART}_restart", record)
    print(side, "restart exit", code, "from step", checkpoint)


def product(variant: str) -> None:
    """The 320x120 dust release under core: base from rest, the variant on its flows."""
    path, copy_to = paths("product", variant)
    fresh(path)
    args = [str(config_path("product", variant)), "--out", str(path)]
    if variant == "variant":
        args += ["--flows-from", str(paths("product", "base")[0])]
    code, wall = script(args, copy_to / f"{variant}.log")
    finish(
        path,
        copy_to,
        variant,
        {"name": PRODUCT, "variant": variant, "exit": code, "wall_seconds": wall},
    )
    print(PRODUCT, variant, "exit", code, f"{wall:.1f} s")


def jobs() -> list[tuple[list[str], Path, Path | None]]:
    """Every run as (probe arguments, record that marks it done, record it needs)."""
    out: list[tuple[list[str], Path, Path | None]] = []
    base = RUNS / "product" / "base.json"
    out.append((["product", "base"], base, None))
    for side in SIDES:
        for name in SCENARIOS:
            out.append((["run", side, name], RUNS / side / f"{name}.json", None))
        record = RUNS / f"restart_{side}" / f"{RESTART}_restart.json"
        out.append((["restart", side], record, None))
    out.append((["product", "variant"], RUNS / "product" / "variant.json", base))
    return out


def log_line(text: str) -> None:
    """One dated line to the queue's log and to stdout."""
    line = f"{datetime.now().isoformat(timespec='seconds')} {text}"
    with (RESULTS / "queue.log").open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")
    print(line, flush=True)


def queue(processes: int = MAX_PROCESSES) -> int:
    """Start every run not done, never more than PROCESSES at once (at most MAX_PROCESSES)."""
    processes = min(processes, MAX_PROCESSES)
    waiting = [job for job in jobs() if not job[1].exists()]
    running: dict[str, subprocess.Popen] = {}
    failed: list[str] = []
    log_line(f"queue at {commit()[:12]}: {len(waiting)} runs to do")
    while waiting or running:
        for job in list(waiting):
            if len(running) >= processes:
                break
            args, _, needs = job
            if needs is not None and not needs.exists():
                continue
            waiting.remove(job)
            name = "_".join(args)
            logs = RESULTS / "logs"
            logs.mkdir(parents=True, exist_ok=True)
            with (logs / f"{name}.out").open("w") as out:
                running[name] = subprocess.Popen(
                    [str(PYTHON), "-u", str(Path(__file__)), *args],
                    cwd=ROOT,
                    env=os.environ.copy(),
                    stdout=out,
                    stderr=subprocess.STDOUT,
                )
            log_line(f"start {name} pid {running[name].pid}")
        time.sleep(POLL_SECONDS)
        for name, proc in list(running.items()):
            code = proc.poll()
            if code is None:
                continue
            del running[name]
            if code != 0:
                failed.append(name)
            log_line(f"{'done' if code == 0 else 'failed'} {name} exit {code}")
        if (
            not running
            and waiting
            and all(job[2] is not None and not job[2].exists() for job in waiting)
        ):
            failed.extend("_".join(job[0]) for job in waiting)
            log_line("the runs left need a record that was not made")
            break
    log_line(f"queue empty; failed: {failed if failed else 'none'}")
    return 1 if failed else 0


# ---------------------------------------------------------------------------
# The comparison of records


def records(path: Path) -> tuple[dict[str, tuple], dict[str, dict]]:
    """Every dataset's (dtype, shape, bytes) and every object's attributes, by path.

    Attributes are kept as their dtype and bytes when arrays, so that a
    comparison is of bits.
    """
    datasets: dict[str, tuple] = {}
    attrs: dict[str, dict] = {}

    def plain(value: object) -> object:
        if isinstance(value, np.ndarray) and value.dtype.kind in "OSU":
            # Strings (h5py reads a list of str as an object array): by value,
            # since an object array's bytes are its pointers.
            return ("text", value.shape, tuple(str(x) for x in value.ravel()))
        if isinstance(value, np.ndarray):
            return (value.dtype.str, value.shape, value.tobytes())
        if isinstance(value, np.generic):
            return (value.dtype.str, value.tobytes())
        return value

    def visit(name: str, node: object) -> None:
        if isinstance(node, h5py.Dataset):
            value = node[()]
            raw = value if isinstance(value, bytes) else np.asarray(value).tobytes()
            datasets[name] = (node.dtype.str, node.shape, raw)
        attrs[name] = {k: plain(v) for k, v in node.attrs.items()}

    with h5py.File(path, "r") as handle:
        attrs["/"] = {k: plain(v) for k, v in handle.attrs.items()}
        handle.visititems(visit)
    return datasets, attrs


def _measured(name: str, key: str) -> bool:
    """Whether attribute KEY of object NAME is one a run measures (left out)."""
    if name == "config" and key in PROVENANCE_ATTRS:
        return True
    return bool(
        name.startswith("flow/")
        and (key in TIMING_ATTRS or name.endswith("/stage_seconds"))
    )


def difference(new: Path, old: Path) -> dict:
    """What NEW holds that OLD does not, what OLD holds that NEW does not, and what differs.

    Measured attributes (``_measured``) are left out and listed apart.
    """
    (nd, na), (od, oa) = records(new), records(old)
    only_new = sorted(set(nd) - set(od))
    only_old = sorted(set(od) - set(nd))
    datasets = sorted(k for k in set(nd) & set(od) if nd[k] != od[k])
    attributes: list[str] = []
    measured: list[str] = []
    for name in sorted(set(na) | set(oa)):
        x, y = na.get(name, {}), oa.get(name, {})
        for key in sorted(set(x) | set(y)):
            if x.get(key, "<absent>") == y.get(key, "<absent>"):
                continue
            (measured if _measured(name, key) else attributes).append(f"{name}@{key}")
    only_new_objects = sorted(set(na) - set(oa))
    return {
        "new": str(new.relative_to(ROOT)),
        "old": str(old.relative_to(ROOT)),
        "datasets": len(nd),
        "only new": only_new,
        "only old": only_old,
        "differing datasets": datasets,
        "differing attributes": [
            a for a in attributes if a.split("@")[0] not in only_new_objects
        ],
        "measured attributes differing": measured,
        "new objects": only_new_objects,
    }


def sweeps_equal(a: Path, b: Path) -> dict:
    """Whether two run files' sweep counts and cap flags are equal bit for bit."""
    x, y = RunFile(a).read_sweep_counts(), RunFile(b).read_sweep_counts()
    if x is None or y is None:
        return {"equal": False, "held": [x is not None, y is not None]}
    return {
        "equal": bool(
            x.steps.tobytes() == y.steps.tobytes()
            and x.sweeps.tobytes() == y.sweeps.tobytes()
            and x.capped.tobytes() == y.capped.tobytes()
        ),
        "steps": int(x.steps.size),
        "classes": int(x.sweeps.shape[1]),
        "dtype": x.sweeps.dtype.str,
        "sweeps": int(x.sweeps.sum()),
        "capped": int(x.capped.sum()),
        "smallest": int(x.sweeps.min()),
        "largest": int(x.sweeps.max()),
    }


def yaml_difference(a: Path, b: Path) -> list[str]:
    """The keys whose values differ between two run files' stored configurations."""
    x = RunFile(a).read_config().mapping
    y = RunFile(b).read_config().mapping
    out: list[str] = []

    def walk(p: object, q: object, where: str) -> None:
        if isinstance(p, dict) and isinstance(q, dict):
            for key in sorted(set(p) | set(q), key=str):
                walk(p.get(key, "<absent>"), q.get(key, "<absent>"), f"{where}.{key}")
        elif p != q:
            out.append(f"{where.lstrip('.')}: {p!r} / {q!r}")

    walk(x, y, "")
    return out


def instrument_match(path: Path, which: str) -> dict:
    """The core's counts against prompt 97b's instrument's, step by step and class."""
    counts = RunFile(path).read_sweep_counts()
    data = np.load(INSTRUMENT[which])
    classes = sum(1 for key in data.files if key.startswith("sweeps_"))
    theirs = np.stack([data[f"sweeps_{k}"] for k in range(classes)], axis=1)
    steps = data["step"]
    assert counts is not None
    same_steps = counts.steps.tobytes() == steps.astype(np.int64).tobytes()
    differ = (
        [int(x) for x in (counts.sweeps != theirs).sum(axis=0)]
        if counts.sweeps.shape == theirs.shape
        else None
    )
    return {
        "instrument": str(INSTRUMENT[which].relative_to(ROOT)),
        "steps": int(steps.size),
        "same steps": bool(same_steps),
        "steps whose count differs, per class": differ,
        "equal": bool(same_steps and differ is not None and not any(differ)),
    }


def compare_all() -> None:
    """Predictions (a) to (d) from the records, and the pairs beside, into compare.json."""
    out: dict = {
        "commit": commit(),
        "made": datetime.now().isoformat(timespec="seconds"),
    }
    a: dict = {"records": [], "backends": []}
    for side in ("reference", "core"):
        for name in SCENARIOS:
            a["records"].append(
                {
                    "side": side,
                    "name": name,
                    **difference(
                        run_file(side, name), B96 / "runs" / side / f"{name}.h5"
                    ),
                }
            )
    for name in (RESTART, f"{RESTART}_restart"):
        a["records"].append(
            {
                "side": "core",
                "name": name,
                **difference(
                    run_file("restart_core", name),
                    B96 / "runs" / "restart" / f"{name}.h5",
                ),
            }
        )
    for name in SCENARIOS:
        pair = compare_runs.compare(run_file("reference", name), run_file("core", name))
        a["backends"].append(
            {
                "name": name,
                "sweeps": sweeps_equal(
                    run_file("reference", name), run_file("core", name)
                ),
                "verdict": pair.verdict,
                "first tier": pair.first_tier,
                "flips": pair.as_dict()["flips"],
            }
        )
    out["a"] = a
    b = []
    for name in SCENARIOS:
        b.append(
            {
                "name": name,
                **difference(run_file("cuda", name), run_file("core", name)),
                "configuration": yaml_difference(
                    run_file("cuda", name), run_file("core", name)
                ),
                "stages": [
                    RunFile(run_file("cuda", name)).read_config().device_stages,
                    RunFile(run_file("core", name)).read_config().device_stages,
                ],
            }
        )
    out["b"] = b
    base, variant = run_file("product", "base"), run_file("product", "variant")
    pair = compare_runs.compare(base, variant)
    out["c"] = {
        "comparison": pair.as_dict(),
        "lines": compare_runs.report(pair),
        "t15": list(T15_COUNTS),
        "instrument": {
            "base": instrument_match(base, "base"),
            "variant": instrument_match(variant, "variant"),
        },
        "configuration": yaml_difference(base, variant),
    }
    d = []
    for side in SIDES:
        folder = f"restart_{side}"
        whole, cut = run_file(folder, RESTART), run_file(folder, f"{RESTART}_restart")
        record = json.loads(
            (RUNS / folder / f"{RESTART}_restart.json").read_text(encoding="utf-8")
        )
        comparison = compare_runs.compare(whole, cut)
        d.append(
            {
                "side": side,
                "checkpoint": record["checkpoint_step"],
                "stopped after": record["stopped_after"],
                "sweeps": sweeps_equal(whole, cut),
                "bitwise": comparison.bitwise,
                "verdict": comparison.verdict,
            }
        )
    out["d"] = d
    (RESULTS / "compare.json").write_text(
        json.dumps(out, indent=1, default=str) + "\n", encoding="utf-8"
    )
    print("wrote", (RESULTS / "compare.json").relative_to(ROOT))


def main(argv: list[str] | None = None) -> int:
    """The command line."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command")
    parser.add_argument("args", nargs="*")
    parser.add_argument("--processes", type=int, default=MAX_PROCESSES)
    args = parser.parse_args(argv)
    if args.command == "configs":
        write_configs()
    elif args.command == "run":
        run_side(args.args[0], args.args[1])
    elif args.command == "restart":
        restart(args.args[0])
    elif args.command == "product":
        product(args.args[0])
    elif args.command == "queue":
        return queue(args.processes)
    elif args.command == "compare":
        compare_all()
    else:
        print(__doc__)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
