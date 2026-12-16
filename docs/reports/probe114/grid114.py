"""Prompt 114's grid check (Alex, 2026-12-16, option 2): the adapted room's steady solve on 160x60.

Usage, under WSL2 from the repository root, with the project's interpreter
against the installed ``_cfdcore`` (``results/builder110/py.sh``'s settings),
each run alone on the device:

    python docs/reports/probe114/grid114.py run 160x60            # to the 15,000 cap or the rule
    python docs/reports/probe114/grid114.py run 160x60 --cap N    # the same solve stopped at N
    python docs/reports/probe114/grid114.py run 320x120 --cap N   # the product grid's, stopped at N

and then, on either platform:

    python docs/reports/probe114/grid114.py record   # records/grid.json
    python docs/reports/probe114/grid114.py draw     # grid_phases.png

``run`` runs the adapted room's release scenario (``flow114.py``'s) under
``cuda`` with only the grid changed and, as every coarser trial of the
project does, the continuity tolerance at the configuration's own rule for
that grid (``L rho V_min / t_end``: 5e-9 on 160x60's 5 cm cells, the
configuration's 1.25e-9 on 320x120); with ``--cap`` the outer iteration cap
is N instead of 15,000, so the run is the uncapped solve stopped at N (the
solve is deterministic: ``record`` checks each stopped run's residual
history against the full run's). Its run file, checkpoint and log are copied
to ``results/builder114/grid/<grid>_<cap>.*``; the 320x120 runs of
``flow114.py`` (15,000 and 14,863) are read from ``results/builder114/flow``.

``record`` gives, per grid: whether the solve met its rule, its outer count;
if not, the residual's cycle in iterations (the autocorrelation of its
logarithm over the last 6,000 iterations), and at each stopped state the
velocity at two points, jet 1 (2.0 m, 2.0 m, under diffuser 1) and the
return stream (0.25 m, 0.30 m, before the return), whose range over the
states is the cycle's amplitude there. ``draw`` puts two phases of each grid
side by side, half a cycle apart.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))

SCENARIO = ROOT / "configs" / "scenario_equipment_dust_downjets.yaml"
BASE = ROOT / "configs" / "clean_room_adapted_downjets.yaml"
COPIES = ROOT / "results" / "builder114" / "grid"
FLOW = ROOT / "results" / "builder114" / "flow"
WORK = Path.home() / "scratch114" / "grid"
RECORDS = HERE / "records"
CAP = 15000
# The configuration's continuity tolerance, L rho V_min / t_end, for a grid's cells.
LIMIT, RHO, T_END = 1.0e-4, 1.2, 60.0
POINTS = {"jet 1": (2.0, 2.0), "return stream": (0.25, 0.30)}


def tolerance(nx: int, ny: int) -> float:
    return LIMIT * RHO * (8.0 / nx) * (3.0 / ny) / T_END


def run(grid: str, cap: int | None) -> int:
    nx, ny = (int(n) for n in grid.split("x"))
    name = f"{grid}_{cap or CAP}"
    work = WORK / name
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    mapping = yaml.safe_load(SCENARIO.read_text(encoding="utf-8"))
    mapping["scenario"]["base"] = str(BASE)
    mapping["domain"] = {"nx": nx, "ny": ny}
    solver = mapping.setdefault("solver", {})
    solver["backend"] = "cuda"
    solver["mass_imbalance_tol"] = tolerance(nx, ny)
    if cap is not None:
        solver["max_simple_iter"] = cap
    scenario = work / f"{name}.yaml"
    scenario.write_text(yaml.safe_dump(mapping), encoding="utf-8")
    users = subprocess.run(
        [
            "nvidia-smi",
            "--query-compute-apps=pid,process_name",
            "--format=csv,noheader",
        ],
        capture_output=True,
        text=True,
        check=False,
    ).stdout.strip()
    with (work / f"{name}.log").open("w", encoding="utf-8") as sink:
        status = subprocess.run(
            [
                sys.executable,
                str(ROOT / "scripts" / "run_scenario.py"),
                str(scenario),
                "--out",
                str(work / f"{name}.h5"),
            ],
            stdout=sink,
            stderr=subprocess.STDOUT,
            cwd=ROOT,
            check=False,
        ).returncode
    COPIES.mkdir(parents=True, exist_ok=True)
    for path in work.iterdir():
        shutil.copyfile(path, COPIES / path.name)
    print({"name": name, "exit": status, "users_before": users})
    return 0


def state(path: Path) -> dict:
    """A stopped or converged run's last state, from its checkpoint or its run file."""
    import h5py

    check = path.with_name(path.stem + ".checkpoint.h5")
    out: dict = {}
    if check.is_file():
        with h5py.File(check, "r") as handle:
            if "steady_checkpoint" in handle:
                group = handle["steady_checkpoint"]
                out = {
                    "u": group["u"][()],
                    "v": group["v"][()],
                    "outer": int(group.attrs["outer"]),
                    "stop": str(group.attrs["stop_reason"]),
                    "history": group["residual_history"][()],
                }
    if not out:
        with h5py.File(path, "r") as handle:
            (key,) = list(handle["flow"].keys())
            group = handle["flow"][key]
            out = {
                "u": group["u_faces"][()],
                "v": group["v_faces"][()],
                "outer": int(group.attrs["outer"]),
                "stop": str(group.attrs["stop_reason"]),
                "history": None,
            }
    return out


def centred(s: dict) -> tuple[np.ndarray, np.ndarray]:
    u, v = s["u"], s["v"]
    return 0.5 * (u[:, :-1] + u[:, 1:]), 0.5 * (v[:-1] + v[1:])


def at(s: dict, x: float, y: float) -> dict:
    u, v = centred(s)
    ny, nx = u.shape
    i = min(nx - 1, int(x / (8.0 / nx)))
    j = min(ny - 1, int(y / (3.0 / ny)))
    return {
        "u": float(u[j, i]),
        "v": float(v[j, i]),
        "speed": float(np.hypot(u[j, i], v[j, i])),
    }


def period(history: np.ndarray) -> int | None:
    x = np.log(history[-6000:])
    x = x - x.mean()
    ac = np.correlate(x, x, "full")[x.size - 1 :]
    lag = int(np.argmax(ac[50:2000]) + 50)
    return lag if ac[lag] > 0.5 * ac[0] else None


def runs_of(grid: str) -> list[Path]:
    found = [
        p for p in COPIES.glob(f"{grid}_*.h5") if not p.name.endswith(".checkpoint.h5")
    ]
    found.sort(key=lambda p: int(p.stem.split("_")[1]))
    if grid == "320x120":
        found += [FLOW / "earlier.h5", FLOW / "adapted_320x120.h5"]
    return found


def record() -> int:
    out: dict = {"points": {k: list(v) for k, v in POINTS.items()}, "grids": {}}
    for grid in ("160x60", "320x120"):
        states = []
        for path in runs_of(grid):
            if grid == "320x120" and path.name == "earlier.h5":
                s = state_from_checkpoint(FLOW / "earlier.checkpoint.h5")
            else:
                s = state(path)
            states.append(s)
        if not states:
            continue
        states.sort(key=lambda s: s["outer"])
        full = states[-1]
        row: dict = {
            "outers": [s["outer"] for s in states],
            "stops": [s["stop"] for s in states],
            "converged": full["stop"] != "max_simple_iter",
        }
        if full["history"] is not None:
            h = full["history"]
            row["residual_last_1000"] = [float(h[-1000:].min()), float(h[-1000:].max())]
            row["cycle_iterations"] = period(h) if not row["converged"] else None
            row["same_solve"] = all(
                s["history"] is None
                or np.array_equal(s["history"], h[: s["history"].size])
                for s in states
            )
        row["at_points"] = {
            name: [dict(at(s, *xy), outer=s["outer"]) for s in states]
            for name, xy in POINTS.items()
        }
        row["amplitude"] = {
            name: {
                key: float(
                    max(p[key] for p in row["at_points"][name])
                    - min(p[key] for p in row["at_points"][name])
                )
                / 2.0
                for key in ("u", "v", "speed")
            }
            for name in POINTS
        }
        out["grids"][grid] = row
    (RECORDS / "grid.json").write_text(
        json.dumps(out, indent=1) + "\n", encoding="utf-8"
    )
    print(json.dumps(out, indent=1))
    return 0


def state_from_checkpoint(path: Path) -> dict:
    import h5py

    with h5py.File(path, "r") as handle:
        group = handle["steady_checkpoint"]
        return {
            "u": group["u"][()],
            "v": group["v"][()],
            "outer": int(group.attrs["outer"]),
            "stop": str(group.attrs["stop_reason"]),
            "history": group["residual_history"][()],
        }


def draw() -> int:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    record_ = json.loads((RECORDS / "grid.json").read_text(encoding="utf-8"))
    fig, axes = plt.subplots(2, 2, figsize=(14, 7), dpi=130)
    for col, grid in enumerate(("160x60", "320x120")):
        row = record_["grids"].get(grid)
        if row is None:
            continue
        states = []
        for path in runs_of(grid):
            s = (
                state_from_checkpoint(FLOW / "earlier.checkpoint.h5")
                if path.name == "earlier.h5"
                else state(path)
            )
            states.append(s)
        states.sort(key=lambda s: s["outer"])
        cycle = row.get("cycle_iterations")
        last = states[-1]
        pick = [last]
        if cycle:
            half = last["outer"] - cycle // 2
            pick = [min(states, key=lambda s: abs(s["outer"] - half)), last]
        for r, s in enumerate(pick):
            u, v = centred(s)
            ny, nx = u.shape
            xc = (np.arange(nx) + 0.5) * 8.0 / nx
            yc = (np.arange(ny) + 0.5) * 3.0 / ny
            ax = axes[r, col]
            ax.imshow(
                np.hypot(u, v),
                origin="lower",
                extent=(0, 8, 0, 3),
                cmap="viridis",
                vmin=0,
                vmax=0.3,
            )
            ax.streamplot(
                xc, yc, u, v, color="white", density=1.3, linewidth=0.5, arrowsize=0.6
            )
            for x, y in POINTS.values():
                ax.plot(x, y, "o", color="#D55E00", ms=4)
            ax.set_title(
                f"{grid}, outer iteration {s['outer']} ({s['stop']})", fontsize=9
            )
            ax.set_aspect("equal")
        if len(pick) == 1:
            axes[1, col].axis("off")
    fig.tight_layout()
    fig.savefig(HERE / "grid_phases.png")
    plt.close(fig)
    print("wrote", HERE / "grid_phases.png")
    return 0


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["run", "record", "draw"])
    parser.add_argument("grid", nargs="?")
    parser.add_argument("--cap", type=int)
    args = parser.parse_args(argv)
    if args.stage == "run":
        return run(args.grid, args.cap)
    return record() if args.stage == "record" else draw()


if __name__ == "__main__":
    os.environ.setdefault("MPLBACKEND", "Agg")
    sys.exit(main(sys.argv[1:]))
