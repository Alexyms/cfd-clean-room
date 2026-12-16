"""Prompt 114's diagnosis (Alex, 2026-12-16): three runs on 160x60, each changing one thing.

Usage, under WSL2 from the repository root, with the project's interpreter
against the installed ``_cfdcore`` (``results/builder110/py.sh``'s settings),
each run alone on the device (it takes the device's lock):

    python docs/reports/probe114/diag114.py baseline   # the cycling room, sampled
    python docs/reports/probe114/diag114.py d1         # the eddy viscosity frozen
    python docs/reports/probe114/diag114.py d2         # the relaxation factors halved
    python docs/reports/probe114/diag114.py d3         # jet 1 moved to x 3.1 to 3.7 m

and then, on either platform:

    python docs/reports/probe114/diag114.py draw       # diag_history.png

Each run is the adapted room's steady solve on 160x60 under ``cuda``, as
``grid114.py`` runs it (the continuity tolerance at the configuration's rule
for 5 cm cells), called here through ``core_backend.steady_solver`` so that it
can be sampled: with ``solver.checkpoint_interval`` at ``EVERY`` the solve
hands its state over every ``EVERY`` outer iterations (``on_checkpoint``),
and each state's velocity at jet 1 (2.0 m, 2.0 m) and at the return stream
(0.25 m, 0.30 m) is kept, with the whole eddy viscosity over the last
``CYCLE`` iterations. Nothing in ``src/`` or ``core/`` changes; the solve and
its stop are the configuration's.

- ``baseline``: the room as configured on 160x60. Its eddy viscosity's mean
  over the last baseline cycle (``CYCLE``, 114 iterations, T10) is written to
  ``results/builder114/diag/nu_t_cycle_mean.npy``.
- ``d1``: the turbulence section removed and that mean held as a prescribed
  eddy viscosity (``solve_steady(eddy_viscosity=...)``, the solver's own
  path; without the section the walls take no wall functions).
- ``d2``: ``alpha_velocity`` 0.25, ``alpha_pressure`` 0.15 and
  ``turbulence.alpha_turbulence`` 0.35, half the configuration's.
- ``d3``: a diagnostic copy of the room with diffuser 1 at x 3.1 to 3.7 m.

Each run's record is ``records/diag_<name>.json``: the stop, the outer count,
the residual history, the sampled velocities, and when it cycles the cycle's
length in iterations and half the range of each velocity over its last cycle.
"""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))

BASE = ROOT / "configs" / "clean_room_adapted_downjets.yaml"
OUT = ROOT / "results" / "builder114" / "diag"
RECORDS = HERE / "records"
NX, NY = 160, 60
EVERY = 2
CYCLE = 114
POINTS = {"jet 1": (2.0, 2.0), "return stream": (0.25, 0.30)}
# D3's jet 1 lands at x 3.1 to 3.7 m: its velocity is read under its own
# diffuser, at the height the others are read at.
POINTS_D3 = {**POINTS, "jet 1 moved": (3.4, 2.0)}


def config_of(name: str):
    from src.config import SimConfig

    raw = yaml.safe_load(BASE.read_text(encoding="utf-8"))
    raw["domain"].update({"nx": NX, "ny": NY})
    solver = raw["solver"]
    solver["backend"] = "cuda"
    solver["mass_imbalance_tol"] = 1.0e-4 * 1.2 * (8.0 / NX) * (3.0 / NY) / 60.0
    solver["checkpoint_interval"] = EVERY
    if name == "d1":
        del raw["turbulence"]
        for spec in raw["boundaries"].values():
            spec.pop("turbulence_intensity", None)
            spec.pop("dissipation_length", None)
    elif name == "d2":
        solver["alpha_velocity"] = 0.25
        solver["alpha_pressure"] = 0.15
        raw["turbulence"]["alpha_turbulence"] = 0.35
    elif name == "d3":
        raw["boundaries"]["diffuser_1"].update({"x_start": 3.1, "x_end": 3.7})
    return SimConfig.from_dict(raw, BASE.parent)


def cell(x: float, y: float) -> tuple[int, int]:
    return min(NY - 1, int(y / (3.0 / NY))), min(NX - 1, int(x / (8.0 / NX)))


def at(
    u_faces: np.ndarray, v_faces: np.ndarray, x: float, y: float
) -> tuple[float, float]:
    j, i = cell(x, y)
    return (
        float(0.5 * (u_faces[j, i] + u_faces[j, i + 1])),
        float(0.5 * (v_faces[j, i] + v_faces[j + 1, i])),
    )


def cycle_of(history: np.ndarray) -> int | None:
    x = np.log(history[-6000:])
    x = x - x.mean()
    ac = np.correlate(x, x, "full")[x.size - 1 :]
    lag = int(np.argmax(ac[30:3000]) + 30)
    return lag if ac[lag] > 0.5 * ac[0] else None


def run(name: str) -> int:
    from src import core_backend
    from src.boundary_staggered import StaggeredBoundary
    from src.device_lock import hold_for_device
    from src.mesh import Mesh

    config = config_of(name)
    mesh = Mesh(config)
    lock = hold_for_device(print)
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
    solver = core_backend.steady_solver(mesh, config, StaggeredBoundary(mesh, config))
    samples: list[dict] = []
    tail: list[np.ndarray] = []
    cap = config.max_simple_iter

    points = POINTS_D3 if name == "d3" else POINTS

    def keep(checkpoint) -> None:
        s = checkpoint.state
        row = {"outer": int(s.outer)}
        for label, (x, y) in points.items():
            u, v = at(s.u, s.v, x, y)
            row[label] = [u, v]
        samples.append(row)
        if s.nu_t is not None and s.outer > cap - CYCLE:
            tail.append(np.array(s.nu_t))

    eddy = None
    if name == "d1":
        eddy = np.load(OUT / "nu_t_cycle_mean.npy")
    started = time.perf_counter()
    try:
        solver.solve_steady(on_checkpoint=keep, eddy_viscosity=eddy)
        error = None
    except Exception as failure:
        error = f"{type(failure).__name__}: {failure}"
    wall = time.perf_counter() - started
    if lock is not None:
        lock.release()
    history = np.asarray(solver.residual_history)
    OUT.mkdir(parents=True, exist_ok=True)
    if name == "baseline" and tail:
        np.save(OUT / "nu_t_cycle_mean.npy", np.mean(tail, axis=0))
    record: dict = {
        "name": name,
        "grid": [NX, NY],
        "stop": solver.stop_reason,
        "converged": bool(solver.converged),
        "outer": int(history.size),
        "error": error,
        "wall_seconds": wall,
        "users_before": users,
        "every": EVERY,
        "residual_history": history.tolist(),
        "samples": samples,
        "commit": subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True
        ).stdout.strip(),
    }
    if not solver.converged and history.size > 2000:
        length = cycle_of(history)
        record["cycle_iterations"] = length
        if length:
            last = [r for r in samples if r["outer"] > history.size - length]
            record["half_range_last_cycle"] = {
                label: {
                    key: float(
                        (
                            max(r[label][k] for r in last)
                            - min(r[label][k] for r in last)
                        )
                        / 2.0
                    )
                    for k, key in enumerate(("u", "v"))
                }
                for label in points
            }
    RECORDS.mkdir(parents=True, exist_ok=True)
    (RECORDS / f"diag_{name}.json").write_text(
        json.dumps(record) + "\n", encoding="utf-8"
    )
    print(
        {
            k: record.get(k)
            for k in (
                "name",
                "stop",
                "outer",
                "error",
                "wall_seconds",
                "cycle_iterations",
            )
        }
    )
    print(record.get("half_range_last_cycle"))
    return 0


def draw() -> int:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = ["baseline", "d1", "d2", "d3"]
    titles = {
        "baseline": "baseline (the room as configured)",
        "d1": "D1: eddy viscosity frozen at the cycle's mean",
        "d2": "D2: relaxation factors halved",
        "d3": "D3: jet 1 moved to x 3.1 to 3.7 m",
    }
    fig, axes = plt.subplots(len(names), 2, figsize=(13, 11), dpi=130)
    for row, name in enumerate(names):
        path = RECORDS / f"diag_{name}.json"
        if not path.is_file():
            axes[row, 0].axis("off")
            axes[row, 1].axis("off")
            continue
        r = json.loads(path.read_text(encoding="utf-8"))
        h = np.asarray(r["residual_history"])
        axes[row, 0].semilogy(h, lw=0.5, color="#1A1A18")
        axes[row, 0].set_title(f"{titles[name]}: residual ({r['stop']})", fontsize=8)
        outer = np.array([s["outer"] for s in r["samples"]])
        speed = np.array([np.hypot(*s["jet 1"]) for s in r["samples"]])
        window = outer > outer.max() - 1000
        axes[row, 1].plot(outer[window], speed[window], lw=0.8, color="#0072B2")
        axes[row, 1].set_title(
            "jet 1's speed at (2.0 m, 2.0 m), last 1,000 iterations", fontsize=8
        )
        axes[row, 1].set_ylabel("m/s", fontsize=8)
    fig.tight_layout()
    fig.savefig(HERE / "diag_history.png")
    plt.close(fig)
    print("wrote", HERE / "diag_history.png")
    return 0


def main(argv: list[str]) -> int:
    if len(argv) != 1 or argv[0] not in ("baseline", "d1", "d2", "d3", "draw"):
        print(__doc__)
        return 2
    if argv[0] == "draw":
        return draw()
    os.environ.setdefault("MPLBACKEND", "Agg")
    return run(argv[0])


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
