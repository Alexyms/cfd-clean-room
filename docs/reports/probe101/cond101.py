"""Prompt 101b's measurements of the step's conditional nodes and an unrolled stop.

    python docs/reports/probe101/cond101.py nodes --run N [--binary PATH]
    python docs/reports/probe101/cond101.py unroll --run N
    python docs/reports/probe101/cond101.py stages --run N

Run under WSL2 (``results/builder101b/cond.sh``). ``nodes`` runs the compiled
``nodes101b.cu`` (a conditional node's cost per instance and per launch) and
records it beside the machine's state; ``unroll`` times class 0's step on the
three grids' last frames in the fused form and in the unrolled form with
several prefixes, over solves of several lengths (the stop out of reach and the
cap at the length), on a device held busy first, the order rotated, and records
the sweeps each solve took. ``stages`` runs class 0's step on each grid under
Nsight Systems with its node-level graph trace and records each kernel's own
duration (the GPU's clock, start to end), so that a step's time outside the
Jacobi loop is split between the kernels' work and what is left of it for the
nodes. The records go to ``results/builder101b/``; the tables are
``tables101.py``'s.
"""

import argparse
import csv
import hashlib
import itertools
import json
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))

import probe101  # noqa: E402 -- the probe's frames and solvers, after the path is set

RESULTS = ROOT / "results" / "builder101b"
NODES_SOURCE = HERE / "nodes101b.cu"

# The unrolled prefixes and the solve lengths (the cap, with the stop out of
# reach so that every solve takes exactly that many sweeps), the replays in a
# measurement and the rounds.
FORMS = (("unfused", 1), ("fused", 1), *(("unrolled", k) for k in (2, 4, 8, 16)))
LENGTHS = (0, 1, 2, 4, 8, 16)
REPLAYS = 20
ROUNDS = 9


def nodes(run: int, binary: Path) -> None:
    """One process of the conditional-node microbenchmark with the machine's state."""
    record: dict[str, object] = {
        "run": run,
        "started": time.strftime("%Y-%m-%d %H:%M:%S"),
        "source_sha256": hashlib.sha256(NODES_SOURCE.read_bytes()).hexdigest(),
        "windows_before": probe101.windows_load(),
    }
    done = subprocess.run([str(binary)], capture_output=True, text=True, check=True)
    record["rows"] = json.loads(done.stdout)["rows"]
    record["windows_after"] = probe101.windows_load()
    record["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    (RESULTS / f"cond_{run}.json").write_text(
        json.dumps(record, indent=1) + "\n", encoding="utf-8"
    )
    print("cond", run, len(record["rows"]), "rows")


def unroll(run: int) -> None:
    """One process of the unrolled stop's timings on the three grids."""
    import _cfdcore

    record: dict[str, object] = {
        "run": run,
        "started": time.strftime("%Y-%m-%d %H:%M:%S"),
        "module": str(_cfdcore.__file__),
        "device": _cfdcore.cuda_device(),
        "windows_before": probe101.windows_load(),
        "grids": {},
    }
    for grid in probe101.FRAMES:
        f = probe101.frame(grid)
        solvers = {}
        for form, k in FORMS:
            for length in LENGTHS:
                # The conservation limit is 1 so that a short solve's leftover is
                # not a breach: the step's time is read, not its verdict.
                _, device = probe101.both_solvers(
                    f["mesh"],
                    f["spec"],
                    form=form,
                    max_sweeps=length,
                    tol=0.0,
                    limit=1.0,
                )
                if form == "unrolled":
                    device.unroll = k
                probe101.set_up(device, f)
                device.load(0, f["fields"][0])
                solvers[(form, k, length)] = device
        # The device held busy for 1.5 s first (ADR-018 F), then 0.2 s on each solver.
        probe101.busy(next(iter(solvers.values())), 1.5)
        for device in solvers.values():
            probe101.busy(device, 0.2)
        order = list(solvers)
        times: dict[str, list[float]] = {
            f"{form}/{k}/{length}": [] for form, k, length in order
        }
        for r in range(ROUNDS):
            rotated = order[r % len(order) :] + order[: r % len(order)]
            for key in rotated:
                seconds = solvers[key].timed_steps(0, REPLAYS)
                form, k, length = key
                times[f"{form}/{k}/{length}"].append(seconds / REPLAYS)
        sweeps = {}
        for form, k, length in order:
            out = np.empty_like(f["fields"][0])
            step = solvers[(form, k, length)].step(0, f["fields"][0], out)
            sweeps[f"{form}/{k}/{length}"] = int(step.sweeps)
        record["grids"][grid] = {
            "frame": f["run"],
            "replays": REPLAYS,
            "times": times,
            "sweeps": sweeps,
            "median_s": {key: statistics.median(v) for key, v in times.items()},
        }
        print(grid, "done", flush=True)
    record["windows_after"] = probe101.windows_load()
    record["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    (RESULTS / f"unroll_{run}.json").write_text(
        json.dumps(record, indent=1) + "\n", encoding="utf-8"
    )


# The traced run: class 0's fused step, its cap and the steps replayed.
TRACE_CAP = 10
TRACE_STEPS = 100
NSYS = "nsys"


def trace(grid: str) -> None:
    """The traced process: class 0's step on a grid's last frame, replayed."""
    f = probe101.frame(grid)
    _, device = probe101.both_solvers(
        f["mesh"], f["spec"], form="fused", max_sweeps=TRACE_CAP, tol=0.0, limit=1.0
    )
    probe101.set_up(device, f)
    device.load(0, f["fields"][0])
    probe101.busy(device, 1.0)
    for _ in range(TRACE_STEPS):
        device.step_resident(0)


def kernel_name(raw: str) -> str:
    """A traced kernel's name without its namespaces and arguments, a template flag kept."""
    name = re.sub(r"^(void )?(\w+::)*(<unnamed>::)?", "", raw).split("(")[0]
    flag = re.search(r"<\(bool\)(\d)>", raw)
    return name + (f"<{flag.group(1)}>" if flag else "")


def read_trace(path: Path) -> list[list[tuple[str, float]]]:
    """The traced kernels of each step after the first half, as (name, microseconds).

    A step begins at its report's reset kernel; the first half of the steps (the
    busy spell and the recording) is dropped.
    """
    rows = []
    with path.open(newline="", encoding="utf-8") as stream:
        for r in csv.DictReader(stream):
            if not r["Name"].startswith("[CUDA"):
                rows.append(
                    (
                        int(r["Start (ns)"]),
                        int(r["Duration (ns)"]),
                        kernel_name(r["Name"]),
                    )
                )
    rows.sort()
    starts = [i for i, r in enumerate(rows) if r[2] == "reset_kernel"]
    steps = [rows[a:b] for a, b in itertools.pairwise(starts)]
    steps = steps[-TRACE_STEPS // 2 :]
    return [[(name, duration / 1000.0) for _, duration, name in step] for step in steps]


def stages(run: int) -> None:
    """One process of the stage times: each grid's step under Nsight Systems."""
    scratch = Path.home() / "build" / "nsys101b"
    scratch.mkdir(parents=True, exist_ok=True)
    record: dict[str, object] = {
        "run": run,
        "started": time.strftime("%Y-%m-%d %H:%M:%S"),
        "nsys": subprocess.run(
            [NSYS, "--version"], capture_output=True, text=True, check=True
        ).stdout.strip(),
        "cap": TRACE_CAP,
        "windows_before": probe101.windows_load(),
        "grids": {},
    }
    for grid in probe101.FRAMES:
        base = scratch / f"{grid}_{run}"
        subprocess.run(
            [
                NSYS, "profile", "--cuda-graph-trace=node", "-t", "cuda",
                "--force-overwrite", "true", "-o", str(base),
                sys.executable, str(Path(__file__).resolve()), "trace", grid,
            ],
            capture_output=True, check=True,
        )  # fmt: skip
        subprocess.run(
            [
                NSYS, "stats", "--report", "cuda_gpu_trace", "--format", "csv",
                "--output", str(base), "--force-export", "true", f"{base}.nsys-rep",
            ],
            capture_output=True, check=True,
        )  # fmt: skip
        steps = read_trace(Path(f"{base}_cuda_gpu_trace.csv"))
        names: dict[str, list[float]] = {}
        for step in steps:
            seen: dict[str, int] = {}
            for name, duration in step:
                # The three sum batches' kernels are told apart by their order.
                at = seen.get(name, 0)
                seen[name] = at + 1
                names.setdefault(f"{name}#{at}", []).append(duration)
        inside = [d for step in steps for n, d in step if n.startswith("fused_kernel")]
        record["grids"][grid] = {
            "steps": len(steps),
            "kernels_a_step": len(steps[0]),
            "median_us": {k: statistics.median(v) for k, v in names.items()},
            "per_step": {k: len(v) / len(steps) for k, v in names.items()},
            "outside_us": statistics.median(
                sum(
                    d
                    for n, d in step
                    if not n.startswith(("fused_kernel", "reset_kernel"))
                )
                for step in steps
            ),
            "iteration_us": statistics.median(inside),
        }
        print(grid, "traced", flush=True)
    record["windows_after"] = probe101.windows_load()
    record["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    (RESULTS / f"stages_{run}.json").write_text(
        json.dumps(record, indent=1) + "\n", encoding="utf-8"
    )


def main(argv: list[str] | None = None) -> int:
    """Run one of the probe's commands."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=["nodes", "unroll", "stages", "trace"])
    parser.add_argument("grid", nargs="?", default="80x30")
    parser.add_argument("--run", type=int, default=1)
    parser.add_argument(
        "--binary", type=Path, default=Path.home() / "build" / "nodes101b" / "nodes101b"
    )
    args = parser.parse_args(argv)
    RESULTS.mkdir(parents=True, exist_ok=True)
    if args.command == "nodes":
        nodes(args.run, args.binary)
    elif args.command == "unroll":
        unroll(args.run)
    elif args.command == "stages":
        stages(args.run)
    else:
        trace(args.grid)
    return 0


if __name__ == "__main__":
    sys.exit(main())
