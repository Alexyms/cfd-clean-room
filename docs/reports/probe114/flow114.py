"""Prompt 114's flow solve: the adapted room's normal operation on 320x120 under cuda.

Usage, from the repository root:

    # under WSL2, with the project's interpreter against the installed _cfdcore
    # (one BLAS thread, NumPy's AVX-512 loops off: results/builder110/py.sh)
    python docs/reports/probe114/flow114.py run       # alone on the device
    # on either platform, from the copied run file
    python docs/reports/probe114/flow114.py draw      # the two pictures
    python docs/reports/probe114/flow114.py describe  # the numbers the words rest on
    python docs/reports/probe114/flow114.py trial     # the 80x30 trial's record (T12)

``run`` runs the adapted room's release scenario (bench A's top, 120 s) under
``cuda`` through ``scripts/run_scenario.py`` in a working directory on the
Linux file system (``~/scratch114/flow``), after listing the device's compute
processes, and copies the run file, its log and its summary to
``results/builder114/flow/``. The run file holds the flow state the gate and
the batch read (``--flows-from``). Its record, ``records/flow.json``, gives the
outer iterations, the stop's reason and the wall time the run file stores.

``draw`` writes ``flow_velocity.png`` (the speed, with streamlines) and
``flow_eddy_viscosity.png`` (nu_t / nu) beside this file. ``describe`` writes
``records/flow_description.json``: each jet's centreline velocity down to
where it lands, the streamfunction's extrema (the circulations, by sign and
place), and the slowest air (the share of the room below a few speeds, and
where the slow cells are). The words of the report rest on it.
"""

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))

SCENARIO = ROOT / "configs" / "scenario_equipment_dust_downjets.yaml"
WORK = Path.home() / "scratch114" / "flow"
COPIES = ROOT / "results" / "builder114" / "flow"
RUN = Path(os.environ.get("CFD_FLOW114_RUN", COPIES / "adapted_320x120.h5"))
RECORDS = HERE / "records"
CHECKPOINT = RUN.with_name(RUN.stem + ".checkpoint.h5")


def write(name: str, record: object) -> None:
    RECORDS.mkdir(parents=True, exist_ok=True)
    (RECORDS / name).write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")


def device_users() -> list[str]:
    out = subprocess.run(
        [
            "nvidia-smi",
            "--query-compute-apps=pid,process_name",
            "--format=csv,noheader",
        ],
        capture_output=True,
        text=True,
        check=False,
    ).stdout
    return [line.strip() for line in out.splitlines() if line.strip()]


def run() -> int:
    """The scenario under cuda, alone on the device; its exit status."""
    if WORK.exists():
        shutil.rmtree(WORK)
    WORK.mkdir(parents=True)
    mapping = yaml.safe_load(SCENARIO.read_text(encoding="utf-8"))
    mapping["scenario"]["base"] = str(SCENARIO.parent / mapping["scenario"]["base"])
    mapping.setdefault("solver", {})["backend"] = "cuda"
    scenario = WORK / "adapted_320x120.yaml"
    scenario.write_text(yaml.safe_dump(mapping), encoding="utf-8")
    users = device_users()
    started = time.perf_counter()
    log = WORK / "adapted_320x120.log"
    with log.open("w", encoding="utf-8") as sink:
        status = subprocess.run(
            [
                sys.executable,
                str(ROOT / "scripts" / "run_scenario.py"),
                str(scenario),
                "--out",
                str(WORK / "adapted_320x120.h5"),
            ],
            stdout=sink,
            stderr=subprocess.STDOUT,
            cwd=ROOT,
            check=False,
        ).returncode
    wall = time.perf_counter() - started
    COPIES.mkdir(parents=True, exist_ok=True)
    for path in WORK.iterdir():
        shutil.copyfile(path, COPIES / path.name)
    record = {
        "exit": status,
        "wall_seconds": wall,
        "users_before": users,
        "finished": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "environment": {
            "platform": sys.platform,
            "python": sys.version.split()[0],
            "NPY_DISABLE_CPU_FEATURES": os.environ.get("NPY_DISABLE_CPU_FEATURES"),
            "commit": subprocess.run(
                ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True
            ).stdout.strip(),
        },
    }
    if status == 0 or (WORK / "adapted_320x120.h5").is_file():
        record["flow"] = flow_attributes(COPIES / "adapted_320x120.h5")
    write("flow.json", record)
    print(json.dumps(record, indent=1))
    return status


def flow_attributes(path: Path) -> dict:
    import h5py

    with h5py.File(path, "r") as handle:
        (key,) = list(handle["flow"].keys())
        attrs = dict(handle["flow"][key].attrs)
    return {
        "fingerprint": key,
        "outer": int(attrs["outer"]),
        "stop_reason": str(attrs["stop_reason"]),
        "wall_seconds": float(attrs["wall_seconds"]),
    }


def fields() -> dict:
    """The stored flow state at cell centres, with the room's geometry."""
    import h5py

    from src.config import SimConfig
    from src.mesh import SOLID, Mesh

    with h5py.File(RUN, "r") as handle:
        if "flow" in handle:
            (key,) = list(handle["flow"].keys())
            group = handle["flow"][key]
            u_faces = group["u_faces"][()]
            v_faces = group["v_faces"][()]
            nu_t = group["nu_t"][()]
        else:
            # A solve that stopped at its cap holds no flow state in the run
            # file; its last iterate is the steady checkpoint's.
            with h5py.File(CHECKPOINT, "r") as check:
                group = check["steady_checkpoint"]
                u_faces = group["u"][()]
                v_faces = group["v"][()]
                nu_t = group["nu_t"][()]
    # The room on the grid the run file holds (320x120; a trial's coarser).
    raw = yaml.safe_load(
        (ROOT / "configs" / "clean_room_adapted_downjets.yaml").read_text(
            encoding="utf-8"
        )
    )
    raw["domain"]["ny"], raw["domain"]["nx"] = nu_t.shape
    config = SimConfig.from_dict(raw, ROOT / "configs")
    mesh = Mesh(config)
    solid = mesh.cell_type == SOLID
    u = 0.5 * (u_faces[:, :-1] + u_faces[:, 1:])
    v = 0.5 * (v_faces[:-1, :] + v_faces[1:, :])
    speed = np.hypot(u, v)
    for array in (u, v, speed, nu_t):
        array[solid] = np.nan
    nu = config.mu / config.rho
    # The streamfunction from the faces: psi(x, y) = integral of u dy from the
    # floor along each column of x faces, metres squared per second.
    dy = np.diff(mesh.y)[:, None]
    psi_faces = np.vstack([np.zeros((1, u_faces.shape[1])), np.cumsum(u_faces * dy, 0)])
    return {
        "config": config,
        "mesh": mesh,
        "u": u,
        "v": v,
        "speed": speed,
        "nu_ratio": nu_t / nu,
        "solid": solid,
        "psi": psi_faces,
    }


def draw() -> int:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    f = fields()
    mesh, config = f["mesh"], f["config"]
    extent = (0.0, config.room_width, 0.0, config.room_height)

    def frame(ax: object, title: str) -> None:
        for o in config.obstacles:
            ax.add_patch(
                plt.Rectangle(
                    (o.x_start, o.y_start),
                    o.x_end - o.x_start,
                    o.y_end - o.y_start,
                    color="#C9C7BF",
                )
            )
            ax.text(
                (o.x_start + o.x_end) / 2,
                (o.y_start + o.y_end) / 2,
                o.name.replace("_", " "),
                ha="center",
                va="center",
                fontsize=8,
            )
        for b in config.boundaries.values():
            if b.location == "top":
                ax.plot([b.x_start, b.x_end], [3.0, 3.0], color="#0072B2", lw=5)
            elif b.location == "left":
                ax.plot([0, 0], [b.y_start, b.y_end], color="#1A1A18", lw=5, ls=":")
        ax.set_xlim(0, config.room_width)
        ax.set_ylim(0, config.room_height)
        ax.set_aspect("equal")
        ax.set_xlabel("x, m")
        ax.set_ylabel("y, m")
        ax.set_title(title, fontsize=10)

    fig, ax = plt.subplots(figsize=(11, 4.6), dpi=150)
    image = ax.imshow(
        f["speed"], origin="lower", extent=extent, cmap="viridis", vmin=0.0, vmax=0.3
    )
    u = np.where(f["solid"], 0.0, f["u"])
    v = np.where(f["solid"], 0.0, f["v"])
    ax.streamplot(
        mesh.xc, mesh.yc, u, v, color="white", density=1.6, linewidth=0.6, arrowsize=0.8
    )
    frame(ax, "Adapted room, normal operation: speed (m/s) and streamlines, 320x120")
    fig.colorbar(image, ax=ax, label="speed, m/s", shrink=0.85)
    fig.tight_layout()
    fig.savefig(HERE / "flow_velocity.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, 4.6), dpi=150)
    image = ax.imshow(f["nu_ratio"], origin="lower", extent=extent, cmap="magma")
    frame(
        ax, "Adapted room, normal operation: eddy viscosity over molecular, nu_t / nu"
    )
    fig.colorbar(image, ax=ax, label="nu_t / nu", shrink=0.85)
    fig.tight_layout()
    fig.savefig(HERE / "flow_eddy_viscosity.png")
    plt.close(fig)
    print("wrote", HERE / "flow_velocity.png", HERE / "flow_eddy_viscosity.png")
    return 0


def describe() -> int:
    f = fields()
    mesh, config = f["mesh"], f["config"]
    xc, yc = mesh.xc, mesh.yc
    out: dict = {"jets": [], "circulations": [], "slow": {}}
    for name, b in config.boundaries.items():
        if b.type != "velocity_inlet":
            continue
        columns = (xc > b.x_start) & (xc < b.x_end)
        profile = []
        for y in (2.75, 2.5, 2.0, 1.5, 1.2, 1.0, 0.5, 0.2):
            j = int(np.argmin(np.abs(yc - y)))
            v = f["v"][j, columns]
            profile.append(
                {
                    "y": float(yc[j]),
                    "mean_v": None if np.isnan(v).all() else float(np.nanmean(v)),
                    "min_v": None if np.isnan(v).all() else float(np.nanmin(v)),
                }
            )
        out["jets"].append(
            {"name": name, "span": [b.x_start, b.x_end], "profile": profile}
        )
    # The circulations: the streamfunction's extrema on the faces' grid, each
    # with its sign (positive: counter-clockwise, as x right and y up) and the
    # flow it turns, against the supply's 0.2667 m^2/s.
    psi = f["psi"]
    xs = mesh.x
    ys = mesh.y
    half = 10
    padded = np.pad(psi, half, mode="edge")
    windows = np.lib.stride_tricks.sliding_window_view(padded, (2 * half + 1,) * 2)
    peaks = (psi == windows.max(axis=(2, 3))) | (psi == windows.min(axis=(2, 3)))
    found = []
    for j, i in np.argwhere(peaks):
        if j in (0, psi.shape[0] - 1) or i in (0, psi.shape[1] - 1):
            continue
        found.append({"x": float(xs[i]), "y": float(ys[j]), "psi": float(psi[j, i])})
    found.sort(key=lambda p: -abs(p["psi"]))
    out["circulations"] = found[:12]
    out["psi_range"] = [float(np.nanmin(psi)), float(np.nanmax(psi))]
    air = ~f["solid"]
    speed = f["speed"]
    for limit in (0.01, 0.02, 0.05):
        slow = air & (speed < limit)
        out["slow"][str(limit)] = {
            "share_of_air": float(slow.sum() / air.sum()),
            "quadrants": {
                f"x{qx}_y{qy}": float(
                    (
                        slow
                        & ((xc >= qx)[None, :] & (xc < qx + 2.0)[None, :])
                        & ((yc >= qy)[:, None] & (yc < qy + 1.5)[:, None])
                    ).sum()
                    / max(1, air.sum())
                )
                for qx in (0.0, 2.0, 4.0, 6.0)
                for qy in (0.0, 1.5)
            },
        }
    out["speed_max"] = float(np.nanmax(speed))
    out["nu_ratio"] = {
        "median": float(np.nanmedian(f["nu_ratio"])),
        "max": float(np.nanmax(f["nu_ratio"])),
    }
    write("flow_description.json", out)
    print(json.dumps(out, indent=1))
    return 0


def stopped() -> int:
    """The record of a solve that did not meet its rule, from its steady checkpoint and log.

    Writes ``records/flow.json`` (the run's exit, the checkpoint's outer count
    and stop, the solve's wall time from the run file's and the checkpoint's
    modification times, as copied from the Linux file system's, given here)
    and ``flow_residuals.png``: the residual of every outer iteration, and the
    last 100 iterations' velocity and eddy viscosity steps the stopping rule
    reads.
    """
    import h5py
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with h5py.File(CHECKPOINT, "r") as handle:
        group = handle["steady_checkpoint"]
        attrs = dict(group.attrs)
        history = group["residual_history"][()]
        velocity = group["velocity_steps"][()]
        viscosity = group["viscosity_steps"][()]
    started, ended = (float(v) for v in os.environ["CFD_FLOW114_TIMES"].split(","))
    record = {
        "exit": 1,
        "wall_seconds": ended - started,
        "wall_from": "the run file's creation and the checkpoint's last write on the Linux file system",
        "users_before": [],
        "environment": {"commit": os.environ.get("CFD_FLOW114_COMMIT", "")},
        "flow": {
            "fingerprint": str(attrs["fingerprint"]),
            "outer": int(attrs["outer"]),
            "stop_reason": str(attrs["stop_reason"]),
            "wall_seconds": ended - started,
        },
        "residual": {
            "first": float(history[0]),
            "min": float(history.min()),
            "argmin": int(history.argmin()),
            "last_1000_min": float(history[-1000:].min()),
            "last_1000_max": float(history[-1000:].max()),
            "last": float(history[-1]),
        },
        "velocity_steps_last_100": [float(velocity.min()), float(velocity.max())],
        "viscosity_steps_last_100": [float(viscosity.min()), float(viscosity.max())],
        "tolerance": 1.0e-6,
    }
    write("flow.json", record)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), dpi=150)
    axes[0].semilogy(np.arange(history.size), history, lw=0.6, color="#1A1A18")
    axes[0].set_xlabel("outer iteration")
    axes[0].set_ylabel("SIMPLE residual")
    axes[0].set_title("Every outer iteration, to the 15,000 cap", fontsize=10)
    n = np.arange(history.size - velocity.size, history.size)
    axes[1].semilogy(n, velocity, lw=0.8, label="velocity step", color="#0072B2")
    axes[1].semilogy(n, viscosity, lw=0.8, label="eddy viscosity step", color="#D55E00")
    axes[1].axhline(
        1.0e-6, color="#8A8A82", ls="--", lw=0.8, label="iteration_error_tol"
    )
    axes[1].set_xlabel("outer iteration")
    axes[1].set_title("The last 100: what the stopping rule reads", fontsize=10)
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(HERE / "flow_residuals.png")
    plt.close(fig)
    print(json.dumps(record, indent=1))
    return 0


EARLIER = 14863  # half the residual's 273-iteration cycle before the cap


def earlier() -> int:
    """The same solve stopped half a cycle before the cap, for a second state to draw.

    The scenario of ``run`` with ``solver.max_simple_iter`` at ``EARLIER``
    instead of 15,000, alone on the device: nothing else changes, so the
    solve is the capped one's to that iteration. Its steady checkpoint is
    copied to ``results/builder114/flow/earlier.checkpoint.h5``.
    """
    work = WORK.parent / "flow_earlier"
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    mapping = yaml.safe_load(SCENARIO.read_text(encoding="utf-8"))
    mapping["scenario"]["base"] = str(SCENARIO.parent / mapping["scenario"]["base"])
    mapping.setdefault("solver", {}).update(
        {"backend": "cuda", "max_simple_iter": EARLIER}
    )
    scenario = work / "earlier.yaml"
    scenario.write_text(yaml.safe_dump(mapping), encoding="utf-8")
    users = device_users()
    with (work / "earlier.log").open("w", encoding="utf-8") as sink:
        status = subprocess.run(
            [
                sys.executable,
                str(ROOT / "scripts" / "run_scenario.py"),
                str(scenario),
                "--out",
                str(work / "earlier.h5"),
            ],
            stdout=sink,
            stderr=subprocess.STDOUT,
            cwd=ROOT,
            check=False,
        ).returncode
    COPIES.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(work / "earlier.checkpoint.h5", COPIES / "earlier.checkpoint.h5")
    shutil.copyfile(work / "earlier.log", COPIES / "earlier.log")
    print({"exit": status, "users_before": users})
    return 0


def two_states() -> int:
    """``flow_two_states.png``: the last iterate and the one half a cycle before, and their difference."""
    import h5py
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from src.config import SimConfig
    from src.mesh import SOLID, Mesh

    config = SimConfig(ROOT / "configs" / "clean_room_adapted_downjets.yaml")
    mesh = Mesh(config)
    solid = mesh.cell_type == SOLID
    states = []
    for path in (COPIES / "earlier.checkpoint.h5", CHECKPOINT):
        with h5py.File(path, "r") as handle:
            group = handle["steady_checkpoint"]
            u = group["u"][()]
            v = group["v"][()]
            states.append(
                (
                    int(group.attrs["outer"]),
                    0.5 * (u[:, :-1] + u[:, 1:]),
                    0.5 * (v[:-1] + v[1:]),
                )
            )
    extent = (0.0, config.room_width, 0.0, config.room_height)
    fig, axes = plt.subplots(3, 1, figsize=(10, 11), dpi=130)
    for ax, (outer, u, v) in zip(axes[:2], states, strict=True):
        speed = np.where(solid, np.nan, np.hypot(u, v))
        ax.imshow(
            speed, origin="lower", extent=extent, cmap="viridis", vmin=0, vmax=0.3
        )
        ax.streamplot(
            mesh.xc,
            mesh.yc,
            np.where(solid, 0, u),
            np.where(solid, 0, v),
            color="white",
            density=1.4,
            linewidth=0.5,
            arrowsize=0.7,
        )
        ax.set_title(
            f"Outer iteration {outer}: speed (0 to 0.3 m/s) and streamlines",
            fontsize=10,
        )
        ax.set_aspect("equal")
    (_, u0, v0), (_, u1, v1) = states
    change = np.where(solid, np.nan, np.hypot(u1 - u0, v1 - v0))
    image = axes[2].imshow(change, origin="lower", extent=extent, cmap="magma")
    axes[2].set_title(
        f"The change between them, m/s (largest {np.nanmax(change):.3f})", fontsize=10
    )
    axes[2].set_aspect("equal")
    fig.colorbar(image, ax=axes[2], shrink=0.8)
    fig.tight_layout()
    fig.savefig(HERE / "flow_two_states.png")
    plt.close(fig)
    record = json.loads((RECORDS / "flow.json").read_text(encoding="utf-8"))
    record["two_states"] = {
        "outer": [states[0][0], states[1][0]],
        "largest_change": float(np.nanmax(change)),
        "median_change": float(np.nanmedian(change)),
    }
    write("flow.json", record)
    print(record["two_states"])
    return 0


def trial() -> int:
    """The record of the 80x30 trial's steady solve, which met its stopping rule.

    Reads the trial's run file (``CFD_FLOW114_TRIAL``, default
    ``results/builder114/trial/flow.h5``, a CPU run of the adapted room under
    the reference backend, made while the page had two rooms) and writes
    ``records/steady_80x30.json``: the outer iterations to the stop, the stop's
    reason, the stopping rule's readings at the stop, the tolerances the
    configuration sets, the configuration's hash and the commit the run file
    names. The table T12 reads it.
    """
    import h5py
    import yaml

    path = Path(
        os.environ.get(
            "CFD_FLOW114_TRIAL", ROOT / "results" / "builder114" / "trial" / "flow.h5"
        )
    )
    with h5py.File(path, "r") as handle:
        (key,) = list(handle["flow"].keys())
        group = handle["flow"][key]
        attrs = dict(group.attrs)
        readings = {name: float(v) for name, v in group["rule_readings"].attrs.items()}
        stages = {name: float(v) for name, v in group["stage_seconds"].attrs.items()}
        config = dict(handle["config"].attrs)
        text = handle["config/yaml"][()]
    parsed = yaml.safe_load(text.decode() if isinstance(text, bytes) else text)
    solver = parsed["solver"]
    record = {
        "fingerprint": key,
        "outer": int(attrs["outer"]),
        "stop_reason": str(attrs["stop_reason"]),
        "wall_seconds": float(attrs["wall_seconds"]),
        "stage_seconds": stages,
        "rule_readings": readings,
        "grid": [int(parsed["domain"]["nx"]), int(parsed["domain"]["ny"])],
        "backend": str(solver["backend"]),
        "stopping_rule": str(solver["stopping_rule"]),
        "iteration_error_tol": float(solver["iteration_error_tol"]),
        "mass_imbalance_tol": float(solver["mass_imbalance_tol"]),
        "max_simple_iter": int(solver["max_simple_iter"]),
        "config_sha256": str(config["sha256"]),
        "commit": str(config["commit"]),
        "started": str(config["started"]),
        "machine": str(config["machine"]),
    }
    write("steady_80x30.json", record)
    print(json.dumps(record, indent=1))
    return 0


def main(argv: list[str]) -> int:
    stages = {
        "trial": trial,
        "run": run,
        "draw": draw,
        "describe": describe,
        "stopped": stopped,
        "earlier": earlier,
        "two_states": two_states,
    }
    if len(argv) != 1 or argv[0] not in stages:
        print(__doc__)
        return 2
    return stages[argv[0]]()


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
