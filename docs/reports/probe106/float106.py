"""Prompt 106's probe of the class step's flux in single precision on the CPU core (ADR-018 H).

    python docs/reports/probe106/float106.py runs [--names N ...] [--sides float double]
    python docs/reports/probe106/float106.py check
    python docs/reports/probe106/float106.py compare

Run under WSL2 with the Linux environment, from the checkout. The float flux
lives in a copy of the checkout on the Linux file system (``~/f106/tree``), made
from HEAD's archive by ``float_tree.sh`` (beside this file), which applies the
edit (``make_patch.py``, written out as ``float_flux.patch``) and builds the CPU core's Python
module without CUDA into ``~/build/f106``; ``core/`` here is never changed. The
edit is inert unless ``CFD_PROBE106_FLOAT_FLUX`` is set when a process starts:
``transport`` forms the transport solver's advective flux in float (the class
step's flux and its limiter, every input rounded to float at the face and the
face flux widened back to double); ``all`` forms every ``advective_flux`` call in
float, the binding's free function among them. Every sum, residual, stop and the
budget stay double.

- ``runs``: the five 320x120 product scenarios and the dust release on 80x30 and
  160x60 through the copy's ``scripts/run_scenario.py`` with prompt 105's
  ``core`` scenario files, under ``float`` (the switch at ``transport``) and,
  where no double run of record exists, under ``double`` (the switch unset, the
  same build); two processes at once, one BLAS thread each. Files are written
  on the Linux file system and copied into ``results/builder106/float/``.
- ``check``: prompt 87's captured ``advective_flux`` calls
  (``results/builder87/captures/``) through the copy's module, once with the
  switch at ``all`` and once unset, each in its own process, against the
  captured output (the reference's, which the CPU core equals bit for bit):
  unset, every bit equal; at ``all``, faces that differ, by an amount of single
  precision's size. Into ``results/builder106/float/check.json``.
- ``compare``: each float run against its double run by ``scripts/compare_runs.py``,
  and the double dust release on 80x30 made here against prompt 105's by bytes;
  into ``results/builder106/float/compare.json``.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RESULTS = ROOT / "results" / "builder106" / "float"
TREE = Path.home() / "f106" / "tree"
BUILD = Path.home() / "build" / "f106"
LINUX_RUNS = Path.home() / "f106" / "runs"
PYTHON = Path.home() / ".venvs" / "cfd_clean_room" / "bin" / "python"
CONFIGS = ROOT / "results" / "builder105" / "configs" / "core"
# Prompt 105's double core runs (c524f3d; the CPU core's arithmetic is main's).
DOUBLE_OF_RECORD = ROOT / "results" / "builder105" / "runs" / "core"
NAMES_320 = ("dust320", "door320", "breach320", "clean320", "seal320")
NAMES_BAND = ("dust80", "dust160")
SWITCH = "CFD_PROBE106_FLOAT_FLUX"
MAX_PROCESSES = 2
# An amount of single precision's size: the largest face difference over the
# call's largest face flux, between these (float's unit roundoff is 6.0e-8).
SINGLE_SIZE = (1e-9, 1e-5)

sys.path.insert(0, str(ROOT))


def env(switch: str | None) -> dict[str, str]:
    """The run's environment: one BLAS thread, NumPy's AVX-512 loops off, the copy first."""
    e = dict(os.environ)
    e.update(
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        NPY_DISABLE_CPU_FEATURES="X86_V4",
        PYTHONPATH=f"{BUILD}:{TREE}",
    )
    e.pop(SWITCH, None)
    if switch is not None:
        e[SWITCH] = switch
    return e


def jobs(names: list[str], sides: list[str]) -> list[tuple[str, str]]:
    """The runs asked for: every float run, and double runs with no run of record."""
    out = []
    for name in names:
        for side in sides:
            # dust80 is remade under double to show the edit is inert when off.
            of_record = (DOUBLE_OF_RECORD / f"{name}.h5").exists()
            if side == "double" and of_record and name != "dust80":
                continue
            out.append((side, name))
    return out


def runs(names: list[str], sides: list[str]) -> None:
    """The queue: at most MAX_PROCESSES at once, the 320x120 runs first."""
    queue = jobs(names, sides)
    running: list[tuple[subprocess.Popen, str, str, float, object]] = []
    (RESULTS / "logs").mkdir(parents=True, exist_ok=True)
    while queue or running:
        while queue and len(running) < MAX_PROCESSES:
            side, name = queue.pop(0)
            path = LINUX_RUNS / side / f"{name}.h5"
            path.parent.mkdir(parents=True, exist_ok=True)
            for p in (path, path.with_name(path.stem + ".checkpoint.h5")):
                if p.exists():
                    p.unlink()
            log = (RESULTS / "logs" / f"{side}_{name}.log").open("w", encoding="utf-8")
            proc = subprocess.Popen(
                [
                    str(PYTHON),
                    "-u",
                    str(TREE / "scripts" / "run_scenario.py"),
                    str(CONFIGS / f"{name}.yaml"),
                    "--out",
                    str(path),
                ],
                cwd=TREE,
                env=env("transport" if side == "float" else None),
                stdout=log,
                stderr=subprocess.STDOUT,
            )
            running.append((proc, side, name, time.perf_counter(), log))
            print("started", side, name, flush=True)
        time.sleep(5.0)
        for item in list(running):
            proc, side, name, started, log = item
            if proc.poll() is None:
                continue
            running.remove(item)
            log.close()
            wall = time.perf_counter() - started
            path = LINUX_RUNS / side / f"{name}.h5"
            copy_to = RESULTS / "runs" / side
            copy_to.mkdir(parents=True, exist_ok=True)
            if path.exists():
                shutil.copy2(path, copy_to / path.name)
            record = {
                "side": side,
                "name": name,
                "exit": proc.returncode,
                "wall_seconds": wall,
                "switch": "transport" if side == "float" else None,
                "commit": head_commit(),
                "patch_sha256": patch_hash(),
            }
            (copy_to / f"{name}.json").write_text(
                json.dumps(record, indent=1) + "\n", encoding="utf-8"
            )
            print("finished", side, name, proc.returncode, round(wall), flush=True)


def head_commit() -> str:
    """HEAD's hash read from the checkout's files (git runs on Windows only)."""
    sys.path.insert(0, str(ROOT / "docs" / "reports" / "probe102"))
    import probe102

    return probe102.commit()


def patch_hash() -> str:
    """The patch's SHA-256, which names the copy's edit."""
    import hashlib

    return hashlib.sha256((HERE / "float_flux.patch").read_bytes()).hexdigest()


def check_one(mode: str) -> None:
    """Every captured call through the copy's module in this process; rows to stdout."""
    import _cfdcore
    import numpy as np

    assert Path(_cfdcore.__file__).parent == BUILD, _cfdcore.__file__
    sys.path.insert(0, str(ROOT / "docs" / "reports" / "probe87"))
    import probe87

    rows = []
    for name in ("dust80", "dust320", "flow80"):
        calls, _ = probe87.load(name)
        _, scheme = probe87.core_scheme(name)
        for i, call in enumerate(calls):
            out = np.full(call["flux"].shape, np.nan)
            _cfdcore.advective_flux(
                scheme,
                int(call["d"]),
                call["c"],
                call["flux"],
                call["inflow"],
                bool(call["upwind"]),
                out,
                call.get("vents"),
            )
            ref = call["out"]
            differ = out.view(np.uint64) != ref.view(np.uint64)
            scale = float(np.abs(ref).max())
            diff = np.abs(out - ref)
            nonzero = ref != 0.0
            per_face = diff[nonzero] / np.abs(ref[nonzero])
            rows.append(
                {
                    "capture": name,
                    "call": i,
                    "d": int(call["d"]),
                    "upwind": bool(call["upwind"]),
                    "faces": int(ref.size),
                    "nonzero_faces": int(nonzero.sum()),
                    "differing_faces": int(differ.sum()),
                    "largest_over_scale": float(diff.max() / scale) if scale else 0.0,
                    "per_face_median": float(np.median(per_face))
                    if per_face.size
                    else 0.0,
                    "per_face_max": float(per_face.max()) if per_face.size else 0.0,
                }
            )
    print(json.dumps({"mode": mode, "cfdcore": _cfdcore.__file__, "rows": rows}))


def check() -> None:
    """The captured calls with the switch unset and at "all", each in its own process."""
    record: dict = {"commit": head_commit(), "patch_sha256": patch_hash(), "modes": {}}
    for mode in ("off", "all"):
        done = subprocess.run(
            [str(PYTHON), "-u", str(Path(__file__)), "check-one", "--mode", mode],
            cwd=ROOT,
            env=env("all" if mode == "all" else None),
            capture_output=True,
            text=True,
            check=True,
        )
        record["modes"][mode] = json.loads(done.stdout.strip().splitlines()[-1])
    off = record["modes"]["off"]["rows"]
    on = record["modes"]["all"]["rows"]
    lo, hi = SINGLE_SIZE
    record["summary"] = {
        "calls": len(on),
        "off_differing_faces": sum(r["differing_faces"] for r in off),
        "all_calls_with_flux": sum(1 for r in on if r["nonzero_faces"]),
        "all_calls_differing": sum(1 for r in on if r["differing_faces"]),
        "all_differing_faces": sum(r["differing_faces"] for r in on),
        "all_nonzero_faces": sum(r["nonzero_faces"] for r in on),
        "all_largest_over_scale": max(r["largest_over_scale"] for r in on),
        "all_smallest_over_scale_of_differing": min(
            (r["largest_over_scale"] for r in on if r["differing_faces"]), default=0.0
        ),
        "single_size": list(SINGLE_SIZE),
    }
    s = record["summary"]
    s["holds"] = (
        s["off_differing_faces"] == 0
        and s["all_calls_differing"] == s["all_calls_with_flux"]
        and lo <= s["all_smallest_over_scale_of_differing"]
        and s["all_largest_over_scale"] <= hi
    )
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "check.json").write_text(
        json.dumps(record, indent=1) + "\n", encoding="utf-8"
    )
    print(json.dumps(s, indent=1))


def compare() -> None:
    """Each float run against its double run by compare_runs; the inert check by bytes."""
    sys.path.insert(0, str(ROOT / "scripts"))
    sys.path.insert(0, str(ROOT / "docs" / "reports" / "probe102"))
    import compare_runs
    import probe102

    out: dict = {"commit": head_commit(), "patch_sha256": patch_hash(), "pairs": {}}
    for name in (*NAMES_320, *NAMES_BAND):
        float_path = RESULTS / "runs" / "float" / f"{name}.h5"
        here = RESULTS / "runs" / "double" / f"{name}.h5"
        double_path = (
            here
            if here.exists() and name != "dust80"
            else DOUBLE_OF_RECORD / f"{name}.h5"
        )
        if not float_path.exists():
            continue
        comparison = compare_runs.compare(double_path, float_path)
        out["pairs"][name] = {
            "double": str(double_path.relative_to(ROOT)),
            "float": str(float_path.relative_to(ROOT)),
            "comparison": comparison.as_dict(),
            "report": compare_runs.report(comparison),
        }
        print(name, comparison.verdict, flush=True)
    made = RESULTS / "runs" / "double" / "dust80.h5"
    if made.exists():
        d = probe102.difference(made, DOUBLE_OF_RECORD / "dust80.h5")
        out["inert"] = {
            k: d[k]
            for k in (
                "datasets",
                "only new",
                "only old",
                "differing datasets",
                "differing attributes",
            )
        }
        print("inert", out["inert"]["differing datasets"], flush=True)
    (RESULTS / "compare.json").write_text(
        json.dumps(out, indent=1) + "\n", encoding="utf-8"
    )


def main(argv: list[str] | None = None) -> int:
    """Parse the command line and run the subcommand."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="what", required=True)
    r = sub.add_parser("runs")
    r.add_argument("--names", nargs="+", default=[*NAMES_320, *NAMES_BAND])
    r.add_argument("--sides", nargs="+", default=["float", "double"])
    one = sub.add_parser("check-one")
    one.add_argument("--mode", required=True)
    sub.add_parser("check")
    sub.add_parser("compare")
    args = parser.parse_args(argv)
    if args.what == "runs":
        runs(args.names, args.sides)
    elif args.what == "check-one":
        check_one(args.mode)
    elif args.what == "check":
        check()
    else:
        compare()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
