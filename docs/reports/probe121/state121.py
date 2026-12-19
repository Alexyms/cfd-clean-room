"""Read prompt 121's predicted quantities from the five product run files (prompt 121).

The same code reads the runs of record before the round (prompt 108's, rule
version 5, results/builder108/runs/cuda/) and after it (this round's,
results/builder121/runs/), so a prediction is scored by one instrument on both:

- the wall cells of the normal operation flow state: their y* = u_k y_P / nu on
  each wall side, how many lie below y*_0, and k, eps and nu_t there and over
  every wall cell;
- the bulk air: the speed at the four sensors and the median, 90th percentile
  and mean speed over the air cells;
- each scenario's deposition at its last frame, per surface and class, as a
  share of the particles supplied;
- the 0.5 um channel's detection time at each sensor (``arrival/first_above``
  at the class limit) and each scenario's room recovery and per-class
  recovery times (``recovery/``, the clean-out).

    python docs/reports/probe121/state121.py LABEL RUN_DIR

writes records/state_LABEL.json. h5py and NumPy only, apart from the mesh and
the sensors' cells, which the configuration in the run file gives.
"""

import json
import math
import sys
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from src.config import SimConfig  # noqa: E402
from src.mesh import SOLID, Mesh  # noqa: E402
from src.monitor import sensor_cells  # noqa: E402
from src.turbulence import VARIANTS, Y_STAR_FLOOR  # noqa: E402

HERE = Path(__file__).resolve().parent
# The counter's floor, particles per cubic metre: 20 / (4.71667e-4 m^3/s * 60 s)
# (configs/decision/release_batch.yaml, batch.counter).
FLOOR = 20.0 / (4.71667e-4 * 60.0)
SCENARIOS = ("breach", "clean", "door", "dust", "seal")
SURFACES = ("floor", "ceiling", "wall", "obstacle")
# The budget's columns in the files of prompt 108 and of this round (the
# second adds leftover_absolute at the end).
TERMS = (
    "initial",
    "inflow",
    "outflow",
    "source",
    "floor",
    "ceiling",
    "wall",
    "obstacle",
    "current",
    "leftover",
)


def _config(handle: h5py.File) -> SimConfig:
    text = handle["config/yaml"][()]
    text = text.decode() if isinstance(text, bytes) else str(text)
    import yaml

    raw = yaml.safe_load(text)
    raw.get("solver", {}).pop("backend", None)
    # The film the runs of record were made with, retired since; the mesh and
    # the sensors do not read it.
    raw.get("particles", {}).pop("boundary_layer_thickness", None)
    # A run made under WSL2 names its base by the Linux path; read the same
    # file from either side.
    base = raw.get("scenario", {}).get("base")
    if base is not None and sys.platform == "win32" and base.startswith("/mnt/c/"):
        raw["scenario"]["base"] = "C:/" + base[len("/mnt/c/") :]
    return SimConfig.from_dict(raw, ROOT)


def wall_cells(
    config: SimConfig, mesh: Mesh, k: np.ndarray, eps: np.ndarray, nu_t: np.ndarray
) -> dict:
    """y* on each wall side of the air cells, and k, eps, nu_t below y*_0 and over all."""
    air = mesh.cell_type != SOLID
    padded = np.pad(air, 1, constant_values=False)
    sides = {
        "west": (~padded[1:-1, :-2], (mesh.xc - mesh.x[:-1])[None, :]),
        "east": (~padded[1:-1, 2:], (mesh.x[1:] - mesh.xc)[None, :]),
        "south": (~padded[:-2, 1:-1], (mesh.yc - mesh.y[:-1])[:, None]),
        "north": (~padded[2:, 1:-1], (mesh.y[1:] - mesh.yc)[:, None]),
    }
    c_mu = VARIANTS[config.turbulence.variant].c_mu
    nu = config.mu / config.rho
    u_k = c_mu**0.25 * np.sqrt(np.where(air, k, 0.0))
    stars, below = [], np.zeros_like(air)
    wall = np.zeros_like(air)
    for walled, distance in sides.values():
        at = air & walled
        y_star = (u_k * distance / nu)[at]
        stars.append(y_star)
        below |= at & (u_k * distance / nu < Y_STAR_FLOOR)
        wall |= at
    stars = np.concatenate(stars)
    return {
        "wall_sides": int(stars.size),
        "sides_below_floor": int((stars < Y_STAR_FLOOR).sum()),
        "share_below_floor": float((stars < Y_STAR_FLOOR).mean()),
        "y_star_min": float(stars.min()),
        "y_star_median": float(np.median(stars)),
        "eps_factor_max": float(Y_STAR_FLOOR / stars.min()),
        "cells_below": int(below.sum()),
        "k_median_below": float(np.median(k[below])),
        "eps_median_below": float(np.median(eps[below])),
        "nu_t_median_below": float(np.median(nu_t[below])),
        "k_median_wall": float(np.median(k[wall])),
        "nu_t_median_wall": float(np.median(nu_t[wall])),
        "nu_t_median_air": float(np.median(nu_t[air])),
        "u_k_max": float(u_k[wall].max()),
        "u_k_median_wall": float(np.median(u_k[wall])),
    }


def bulk(mesh: Mesh, cells: list, u_faces: np.ndarray, v_faces: np.ndarray) -> dict:
    u = 0.5 * (u_faces[:, :-1] + u_faces[:, 1:])
    v = 0.5 * (v_faces[:-1, :] + v_faces[1:, :])
    speed = np.hypot(u, v)
    air = mesh.cell_type != SOLID
    return {
        "sensor_speed": [float(speed[j, i]) for j, i in cells],
        "median_speed": float(np.median(speed[air])),
        "p90_speed": float(np.percentile(speed[air], 90)),
        "mean_speed": float(speed[air].mean()),
    }


def scenario(path: Path) -> dict:
    with h5py.File(path, "r") as handle:
        config = _config(handle)
        mesh = Mesh(config)
        names = [str(t) for t in handle["transport/budgets"].attrs.get("terms", TERMS)]
        last = handle["transport/budgets"][-1]
        index = {n: i for i, n in enumerate(names)}
        deposition = {}
        for k in range(last.shape[0]):
            row = last[k]
            supplied = (
                row[index["initial"]] + row[index["inflow"]] + row[index["source"]]
            )
            deposition[str(k)] = {
                s: (
                    float(row[index["deposited_" + s]] / supplied)
                    if supplied > 0
                    else None
                )
                for s in SURFACES
            } | {
                "outflow": float(row[index["outflow"]] / supplied)
                if supplied > 0
                else None
            }
        cells = [tuple(int(x) for x in c) for c in sensor_cells(config, mesh)]
        first = handle["arrival/first_above"][()]
        detection = [
            None
            if not math.isfinite(float(first[0, 2, j, i]))
            else float(first[0, 2, j, i])
            for j, i in cells
        ]
        # The 0.5 um channel at each sensor, every step: the first time it is at
        # or above the counter's floor (ISO 14644-1's 20 particles in a 60 s
        # sample at 28.3 L/min, the page's default floor), seconds.
        times = handle["transport/sensors/times"][()]
        channels = handle["transport/sensors/channels"][()][:, 2, :]
        detection_floor = []
        for n in range(channels.shape[1]):
            hit = np.nonzero(channels[:, n] >= FLOOR)[0]
            detection_floor.append(float(times[hit[0]]) if hit.size else None)
        # The room clean on the 0.5 um channel at the class limit: the first
        # frame after the last one at which any air cell was at or above it.
        air = mesh.cell_type != SOLID
        frames = handle["transport/times"][()]
        channel = sum(handle[f"transport/C_{k}"][()] for k in (2, 3, 4))
        room = channel[:, air].max(axis=1)
        limit = float(handle["arrival/thresholds"][2])
        above = np.nonzero(room >= limit)[0]
        if not above.size:
            clean = 0.0
        elif above[-1] == frames.size - 1:
            clean = math.inf
        else:
            clean = float(frames[above[-1] + 1])
        out = {
            "deposition": deposition,
            "detection_05um": detection,
            "detection_05um_floor": detection_floor,
            "room_clean_05um": clean if math.isfinite(clean) else None,
            "sensors": [str(n) for n in handle["transport/sensors"].attrs["names"]],
        }
        if "recovery" in handle:
            rec = handle["recovery"]
            out["room_recovery_time"] = float(rec.attrs["room_recovery_time"])
            out["recovery_time"] = [float(x) for x in rec["recovery_time"][()]]
        (key,) = list(handle["flow"])[:1]
        flow = handle["flow"][key]
        out["flow"] = {
            "fingerprint": key,
            **{
                a: (v.item() if hasattr(v, "item") else str(v))
                for a, v in flow.attrs.items()
                if a in ("outer", "stop_reason")
            },
        }
        if "k" in flow:
            out["wall"] = wall_cells(
                config, mesh, flow["k"][()], flow["eps"][()], flow["nu_t"][()]
            )
            out["bulk"] = bulk(mesh, cells, flow["u_faces"][()], flow["v_faces"][()])
    return out


def main() -> None:
    label, folder = sys.argv[1], Path(sys.argv[2])
    record = {name: scenario(folder / f"{name}_320x120.h5") for name in SCENARIOS}
    out = HERE / "records" / f"state_{label}.json"
    out.write_text(json.dumps(record, indent=1), encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
