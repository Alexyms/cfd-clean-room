"""Prompt 104's probe: the elementary functions and the momentum predictor on the device.

    bash docs/reports/probe104/run104.sh docs/reports/probe104/probe104.py libm
    bash docs/reports/probe104/run104.sh docs/reports/probe104/probe104.py elementary
    bash docs/reports/probe104/run104.sh docs/reports/probe104/probe104.py replay
    bash docs/reports/probe104/run104.sh docs/reports/probe104/probe104.py capture
    bash docs/reports/probe104/run104.sh docs/reports/probe104/probe104.py timing --run 1

Run under WSL2 with the Linux environment (``~/.venvs/cfd_clean_room``), the
module built with ``CFD_CORE_CUDA=ON``, from the checkout's root. Nothing in
``src/`` changes. Records go to ``results/builder104/``.

- ``libm``: which variant of log, exp and pow this machine's processes call
  (``variants104.c``), the library's hash and package, its tables against Arm's
  (``tables_from_upstream104.c check``), the variants' disassembly, and the
  count of fused multiply-adds in each variant against the device form's
  (``DFMA`` in the SASS of ``elementary.cu``'s kernels).
- ``elementary``: prediction (a), ``elementary104`` on prompt 98's seven captured
  sets and on the random sets, 10^8 arguments or more each.
- ``replay``: prediction (c), prompt 92's 40 captured calls (and their
  stencil_viscosity calls) through the CPU core's predictor and the device's.
- ``capture``: the timing's call, the first outer iteration of a solve
  warm-started from the stored 320x120 product state (prompt 92's timing call).
- ``timing``: prediction (d), that call on the CPU core and on the device in one
  process, alternated in rounds, the device held busy before each of its sets
  and its clocks sampled by ``nvidia-smi`` through each set.
"""

import argparse
import json
import os
import re
import statistics
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RESULTS = ROOT / "results" / "builder104"
# prompt 102's probe reads these at import; this probe uses its environment().
os.environ.setdefault("PROBE102_RESULTS", str(RESULTS))
os.environ.setdefault("PROBE102_RUNS", str(Path.home() / "scratch104" / "runs"))

import numpy as np  # noqa: E402 -- the thread variables are set first

sys.path.insert(0, str(ROOT))
for _probe in ("probe90", "probe92", "probe102"):
    sys.path.insert(0, str(ROOT / "docs" / "reports" / _probe))

import probe90  # noqa: E402 -- follows sys.path.insert
import probe92  # noqa: E402 -- follows sys.path.insert
import probe102  # noqa: E402 -- follows sys.path.insert

from src import core_backend  # noqa: E402 -- follows sys.path.insert

LIBM = Path("/usr/lib/x86_64-linux-gnu/libm.so.6")
OBJDUMP = "objdump"
CUOBJDUMP = "/usr/local/cuda-13.3/bin/cuobjdump"
UPSTREAM = ROOT / "core" / "cuda" / "third_party" / "optimized-routines" / "math"
PROBE_BUILD = Path.home() / "build" / "probe104"
ELEMENTARY = PROBE_BUILD / "elementary104"
CAPTURED_FUNCTIONS = ROOT / "results" / "builder98" / "capture_functions.json"
# The random sets of prediction (a), each of at least 10^8 arguments.
RANDOM_SETS = (
    ("log_all", 100_000_000, 1041),
    ("log_positive", 100_000_000, 1042),
    ("exp_all", 100_000_000, 1043),
    ("exp_finite", 100_000_000, 1044),
    ("pow_band", 100_000_000, 1045),
    ("pow_all", 100_000_000, 1046),
    ("pow_cube", 100_000_000, 1047),
    ("pow_three_halves", 100_000_000, 1048),
    ("pow_square", 100_000_000, 1049),
    ("pow_quarter", 100_000_000, 1050),
)
CASES = ("product80", "vents80", "cavity40", "annex216")
OUTPUTS = ("u_star", "v_star", "a_p_u", "a_p_v")
TIMING_CALL = RESULTS / "timing_call.npz"
ROUNDS = 5
# Each way's calls in a timed set, about 0.7 s of each.
REPEATS = {"cpu": 300, "device": 2000, "device_crossings": 500}
HOLD_SECONDS = 1.0
CLOCK_QUERY = (
    "timestamp,clocks.sm,clocks.mem,pstate,power.draw,temperature.gpu,utilization.gpu"
)


def environment() -> dict:
    """What a record says of its environment (prompt 102's, the device included)."""
    return probe102.environment()


def write(name: str, record: dict) -> None:
    """A record into results/builder104/, with its environment."""
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / name).write_text(
        json.dumps({**record, "environment": environment()}, indent=1) + "\n",
        encoding="utf-8",
    )
    print("wrote", RESULTS / name)


def run(command: list[str], **keys: object) -> str:
    """A command's standard output; its failure is the probe's."""
    done = subprocess.run(command, capture_output=True, text=True, check=True, **keys)
    return done.stdout


# ---------------------------------------------------------------------------
# libm


def _fused(lines: list[str]) -> int:
    """The fused multiply-adds among disassembled instructions."""
    return sum(1 for line in lines if re.search(r"\bvf(n?)m(add|sub)\d{3}sd\b", line))


def libm() -> None:
    """The variants called, the library, its tables and the fused operations' counts."""
    work = Path.home() / "build" / "libm104"
    work.mkdir(parents=True, exist_ok=True)
    run(
        [
            "gcc",
            "-O2",
            str(HERE / "variants104.c"),
            "-o",
            str(work / "variants104"),
            "-ldl",
            "-lm",
        ]
    )
    variants_text = run([str(work / "variants104")])
    variants = {}
    for line in variants_text.splitlines():
        parts = line.split()
        if len(parts) == 9 and parts[1] == "wrapper":
            variants[parts[0]] = {
                "wrapper": parts[2],
                "plt": parts[4],
                "slot": parts[6],
                "variant": parts[8],
            }
    run(
        [
            "gcc",
            "-O2",
            "-std=gnu11",
            "-I",
            str(UPSTREAM),
            str(HERE / "tables_from_upstream104.c"),
            "-o",
            str(work / "tables104"),
            "-ldl",
            "-lm",
        ]
    )
    tables = subprocess.run(
        [str(work / "tables104"), "check"], capture_output=True, text=True
    )
    generated = run([str(work / "tables104"), "generate"])
    in_repository = (
        ROOT / "core" / "cuda" / "src" / "elementary_tables.cuh"
    ).read_text(encoding="utf-8")
    # Each variant runs from its address to the next variant's or function's
    # entry (the dump's layout: exp, log, log2, pow, then another function).
    ranges = {
        "exp": ("0x79b60", "0x79d50"),
        "log": ("0x79d50", "0x79f90"),
        "pow": ("0x7a1e0", "0x7a860"),
    }
    fused = {}
    dump = []
    for name, (start, stop) in ranges.items():
        text = run(
            [
                OBJDUMP,
                "-d",
                "--no-show-raw-insn",
                f"--start-address={start}",
                f"--stop-address={stop}",
                str(LIBM),
            ]
        )
        lines = [
            line for line in text.splitlines() if re.match(r"\s+[0-9a-f]+:\s", line)
        ]
        fused[name] = {"instructions": len(lines), "fused": _fused(lines)}
        dump.extend([f"# {name} variant {start} to {stop}", *lines])
    (RESULTS / "libm").mkdir(parents=True, exist_ok=True)
    (RESULTS / "libm" / "variants.txt").write_text(
        "\n".join(dump) + "\n", encoding="utf-8"
    )
    device = device_fused()
    sha = run(["sha256sum", str(LIBM.resolve())]).split()[0]
    package = run(["dpkg-query", "-W", "-f", "${Version}", "libc6"])
    cpu = run(["grep", "-m1", "model name", "/proc/cpuinfo"]).split(":", 1)[1].strip()
    flags = run(["grep", "-m1", "flags", "/proc/cpuinfo"]).split(":", 1)[1].split()
    write(
        "libm.json",
        {
            "library": str(LIBM.resolve()),
            "sha256": sha,
            "libc6": package,
            "processor": cpu,
            "flags": {f: f in flags for f in ("fma", "avx2", "avx512f", "fma4")},
            "variants": variants,
            "variant_ranges": ranges,
            # The disassembled ranges start where the slots point.
            "ranges_are_the_variants": all(
                int(variants[name]["variant"], 16) == int(start, 16)
                for name, (start, _stop) in ranges.items()
            ),
            "tables_check": {
                "returncode": tables.returncode,
                "output": tables.stdout.splitlines(),
            },
            "tables_generated_equal_repository": generated == in_repository,
            "fused_in_libm": fused,
            "fused_on_device": device,
        },
    )


def sass_counts(path: Path) -> dict[str, dict[str, int]]:
    """DFMA, DMUL and DADD instructions and all instructions, by kernel, in an object's SASS."""
    sass = run([CUOBJDUMP, "-sass", str(path)])
    counts: dict[str, dict[str, int]] = {}
    name = None
    for line in sass.splitlines():
        found = re.search(r"Function : (\S+)", line)
        if found:
            mangled = found.group(1)
            name = mangled
            for kind, tag in (
                ("log", "functionE0E"),
                ("exp", "functionE1E"),
                ("pow", "functionE2E"),
            ):
                if tag in mangled:
                    name = kind
            if "division104" in mangled:
                name = "division"
            if "reciprocal104" in mangled:
                name = "reciprocal"
            counts[name] = {"DFMA": 0, "DMUL": 0, "DADD": 0, "instructions": 0}
            continue
        if name is None:
            continue
        op = re.search(r"/\*[0-9a-f]{4}\*/\s+(?:@!?P\d\s+)?([A-Z0-9_.]+)", line)
        if op:
            counts[name]["instructions"] += 1
            base = op.group(1).split(".")[0]
            if base in ("DFMA", "DMUL", "DADD"):
                counts[name][base] += 1
    return counts


def device_fused() -> dict:
    """DFMA in each kernel of the device form, and in one division under the same flags."""
    objects = list((Path.home() / "build" / "cfd-core").rglob("elementary.cu.o"))
    divisions = list(PROBE_BUILD.rglob("division104.cu.o"))
    if not objects or not divisions:
        return {"error": "no elementary.cu.o in ~/build/cfd-core or division104.cu.o"}
    kernels = sass_counts(objects[0])
    alone = sass_counts(divisions[0])
    division = alone.get("division", {}).get("DFMA", 0)
    reciprocal = alone.get("reciprocal", {}).get("DFMA", 0)
    # The divisions each kernel holds: log's invalid operation; pow's invalid
    # operation and its reciprocal 1 / x^2; none in exp.
    held = {"log": (1, 0), "exp": (0, 0), "pow": (1, 1)}
    return {
        "object": str(objects[0]),
        "kernels": kernels,
        "alone": alone,
        "divisions_and_reciprocals_held": held,
        "fused_less_divisions": {
            k: kernels[k]["DFMA"] - d * division - q * reciprocal
            for k, (d, q) in held.items()
            if k in kernels
        },
    }


# ---------------------------------------------------------------------------
# elementary


def elementary() -> None:
    """Prediction (a): the captured sets and the random sets through elementary104."""
    captured = json.loads(CAPTURED_FUNCTIONS.read_text(encoding="utf-8"))
    rows = []
    for entry in captured["sets"]:
        command = [
            str(ELEMENTARY),
            "captured",
            entry["name"],
            entry["function"],
            entry["x"],
        ]
        if "y" in entry:
            command.append(entry["y"])
        row = json.loads(run(command))
        rows.append(row)
        print(row["set"], row["values"], "differ", row["differ"], flush=True)
    for name, count, seed in RANDOM_SETS:
        row = json.loads(run([str(ELEMENTARY), "random", name, str(count), str(seed)]))
        row["seed"] = seed
        rows.append(row)
        print(row["set"], row["values"], "differ", row["differ"], flush=True)
    write(
        "elementary.json",
        {
            "captured_from": str(CAPTURED_FUNCTIONS.relative_to(ROOT)),
            "captured_commit": captured["environment"].get("commit"),
            "rows": rows,
            "holds": all(r["differ"] == 0 for r in rows),
        },
    )


# ---------------------------------------------------------------------------
# The predictor


def device_predictor(
    mesh: object, config: object, boundary: object, grid: object
) -> object:
    """The device's predictor from ``core_backend.momentum_predictor``'s arguments."""
    import _cfdcore

    edges = boundary.tangential_conditions()
    vents = boundary.vent_faces()
    return _cfdcore.DeviceMomentumPredictor2(
        grid,
        mesh.dx_cell,
        mesh.dy_cell,
        mesh.dx_face,
        mesh.dy_face,
        config.rho,
        config.mu,
        config.alpha_velocity,
        config.momentum_sweeps,
        [
            (edges[e].is_dirichlet, edges[e].value, edges[e].wall_distance)
            for e in ("bottom", "top", "left", "right")
        ],
        vents.normal_u if vents.any else None,
        vents.normal_v if vents.any else None,
    )


def predictors(name: str) -> tuple[object, object, object]:
    """A case's mesh, CPU core's predictor and device's predictor."""
    from src.boundary_staggered import StaggeredBoundary
    from src.mesh import Mesh

    config = probe92.case_config(name)
    mesh = Mesh(config)
    boundary = StaggeredBoundary(mesh, config)
    grid = core_backend.core_grid(mesh)
    cpu = core_backend.momentum_predictor(mesh, config, boundary, grid)
    return mesh, cpu, device_predictor(mesh, config, boundary, grid)


def _bits(a: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(a, dtype=np.float64).view(np.uint64)


def first_difference(a: np.ndarray, b: np.ndarray) -> dict:
    """How many values differ (not both NaNs), and where the first is."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.shape != b.shape:
        return {"count": -1}
    differ = (_bits(a) != _bits(b)) & ~(np.isnan(a) & np.isnan(b))
    out: dict[str, object] = {
        "count": int(np.count_nonzero(differ)),
        "nan_pairs": int(np.count_nonzero(np.isnan(a) & np.isnan(b))),
    }
    if out["count"]:
        at = np.unravel_index(int(np.flatnonzero(differ)[0]), a.shape)
        out["first"] = {
            "at": [int(i) for i in at],
            "cpu": float(a[at]).hex(),
            "device": float(b[at]).hex(),
        }
    return out


def replay(out: str = "replay.json") -> None:
    """Prediction (c): prompt 92's captured calls through both predictors."""
    rows = []
    for name in CASES:
        _mesh, cpu, device = predictors(name)
        for call in probe92.loaded(name):
            row: dict[str, object] = {"case": name, "call": str(call["call"])}
            if row["call"].startswith("stencil"):
                expected = cpu.stencil_viscosity(call["mu_eff"])
                got = device.stencil_viscosity(call["mu_eff"])
                row["what"] = "stencil_viscosity"
                row["differ"] = {
                    k: first_difference(expected[k], got[k]) for k in ("u", "v")
                }
            else:
                args = probe92.arguments(call)
                expected = dict(zip(OUTPUTS, cpu.predict(*args), strict=True))
                got = dict(zip(OUTPUTS, device.predict(*args), strict=True))
                row["what"] = "predict"
                row["field"] = args[3] is not None
                row["wall"] = args[4] is not None
                row["differ"] = {
                    k: first_difference(expected[k], got[k]) for k in OUTPUTS
                }
                # The captured outputs are the reference's; the CPU core's equal them
                # (prompt 92), so the device's equal the reference's too.
                row["reference_differ"] = {
                    k: first_difference(call[k], got[k])["count"] for k in OUTPUTS
                }
                row["unknowns"] = int(
                    (expected["a_p_u"] > 0).sum() + (expected["a_p_v"] > 0).sum()
                )
            rows.append(row)
        mine = [r for r in rows if r["case"] == name]
        bad = [r for r in mine if any(d["count"] for d in r["differ"].values())]
        print(name, len(mine), "calls,", len(bad), "differ", flush=True)
    predicts = [r for r in rows if r["what"] == "predict"]
    write(
        out,
        {
            "rows": rows,
            "predict_calls": len(predicts),
            "predict_equal": sum(
                1 for r in predicts if not any(d["count"] for d in r["differ"].values())
            ),
            "holds": len(predicts) == 40
            and all(not any(d["count"] for d in r["differ"].values()) for r in rows),
        },
    )


# ---------------------------------------------------------------------------
# Timing


def capture() -> None:
    """The timing's call: prompt 92's on the stored 320x120 product state."""
    recorder, source = probe92.captured("product320", 1)
    call = recorder.kept[0]
    np.savez(TIMING_CALL, **call)
    write(
        "timing_call.json",
        {
            "source": source,
            "keys": sorted(call),
            "shape": list(call["p"].shape),
            "field": "mu_eff" in call,
            "wall": "wall_u" in call,
        },
    )


class Clocks:
    """nvidia-smi sampling the device's clocks every 50 ms through a hold and a timed set.

    The sampler starts before the hold, so that the device does not idle between
    the hold and the set; ``summary`` reads the samples whose timestamps fall in
    an interval of the host's clock (``time.time``), nvidia-smi's timestamps
    being the same machine's local time.
    """

    def __enter__(self) -> "Clocks":
        self.process = subprocess.Popen(
            [
                "nvidia-smi",
                f"--query-gpu={CLOCK_QUERY}",
                "--format=csv,noheader,nounits",
                "-lms",
                "50",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        time.sleep(0.3)
        return self

    def __exit__(self, *exc: object) -> None:
        self.process.terminate()
        out, _ = self.process.communicate(timeout=10)
        self.samples = []
        for line in out.splitlines():
            fields = line.split(", ")
            if len(fields) < 7:
                continue
            stamp = datetime.strptime(fields[0], "%Y/%m/%d %H:%M:%S.%f").timestamp()
            self.samples.append((stamp, fields))

    def summary(self, start: float, end: float) -> dict:
        """The SM and memory clocks' range and median, the states and the power, in [start, end]."""
        inside = [f for stamp, f in self.samples if start <= stamp <= end]
        if not inside:
            return {"samples": 0}
        sm = [float(f[1]) for f in inside]
        mem = [float(f[2]) for f in inside]
        power = [float(f[4]) for f in inside if f[4] not in ("[N/A]", "N/A")]
        return {
            "samples": len(inside),
            "sm_mhz": {"min": min(sm), "median": statistics.median(sm), "max": max(sm)},
            "mem_mhz": {
                "min": min(mem),
                "median": statistics.median(mem),
                "max": max(mem),
            },
            "pstates": sorted({f[3] for f in inside}),
            "power_w_median": statistics.median(power) if power else None,
            "utilization_median": statistics.median(float(f[6]) for f in inside),
        }


def timing(run_number: int) -> None:
    """Prediction (d): the CPU core's and the device's calls, alternated in rounds."""
    with np.load(TIMING_CALL) as z:
        call = {k: z[k] for k in z.files}
    args = probe92.arguments(call)
    field = args[3] is not None
    wall = args[4] is not None
    _mesh, cpu, device = predictors("product320")
    expected = cpu.predict(*args)
    equal = all(
        first_difference(a, b)["count"] == 0
        for a, b in zip(expected, device.predict(*args), strict=True)
    )
    # The resident graph recorded before the first timed set.
    device.upload(*args)
    device.time_calls(field, wall, 3)
    before = probe90.windows_load()
    calibration_before = probe90.calibration()
    started = datetime.now().isoformat(timespec="seconds")
    ways = ["cpu", "device", "device_crossings"]
    rounds = []
    for r in range(ROUNDS):
        order = ways[r % len(ways) :] + ways[: r % len(ways)]
        row: dict[str, object] = {"order": order}
        for way in order:
            with Clocks() as clocks:
                held_from = time.time()
                if way != "cpu":
                    device.upload(*args)
                    held = time.perf_counter()
                    while time.perf_counter() - held < HOLD_SECONDS:
                        device.time_calls(field, wall, 20)
                held_to = time.time()
                if way == "cpu":
                    seconds = device.time_cpu(*args, repeats=REPEATS[way])
                elif way == "device":
                    seconds = device.time_calls(field, wall, REPEATS[way])
                else:
                    seconds = []
                    for _ in range(REPEATS[way]):
                        t0 = time.perf_counter()
                        device.predict(*args)
                        seconds.append(time.perf_counter() - t0)
                timed_to = time.time()
            quartiles = statistics.quantiles(seconds, n=4)
            row[way] = {
                "median_s": statistics.median(seconds),
                "min_s": min(seconds),
                "q1_s": quartiles[0],
                "q3_s": quartiles[2],
                "repeats": len(seconds),
                "hold_s": held_to - held_from,
                "set_s": timed_to - held_to,
                "clocks": clocks.summary(held_to, timed_to),
                "clocks_hold": clocks.summary(held_from, held_to),
            }
        row["ratio"] = row["cpu"]["median_s"] / row["device"]["median_s"]
        row["ratio_crossings"] = (
            row["cpu"]["median_s"] / row["device_crossings"]["median_s"]
        )
        rounds.append(row)
        print(
            r,
            {w: round(row[w]["median_s"] * 1e3, 4) for w in ways},
            round(row["ratio"], 2),
            row["device"]["clocks"].get("sm_mhz"),
            flush=True,
        )
    device.upload(*args)
    device_seconds = [device.time_resident(field, wall) for _ in range(50)]
    write(
        f"timing_{run_number}.json",
        {
            "run": run_number,
            "started": started,
            "windows_before": before,
            "windows_after": probe90.windows_load(),
            "calibration_before": calibration_before,
            "calibration_after": probe90.calibration(),
            "equal": equal,
            "field": field,
            "wall": wall,
            "nodes": device.nodes(field, wall),
            "rounds": rounds,
            "device_event_s_median": statistics.median(device_seconds),
            "holds": all(row["ratio"] >= 3.0 for row in rounds),
        },
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("libm", "elementary", "capture"):
        commands.add_parser(name)
    commands.add_parser("replay").add_argument("--out", default="replay.json")
    timed = commands.add_parser("timing")
    timed.add_argument("--run", type=int, required=True)
    args = parser.parse_args(argv)
    if args.command == "libm":
        libm()
    elif args.command == "elementary":
        elementary()
    elif args.command == "replay":
        replay(args.out)
    elif args.command == "capture":
        capture()
    else:
        timing(args.run)
    return 0


if __name__ == "__main__":
    sys.exit(main())
