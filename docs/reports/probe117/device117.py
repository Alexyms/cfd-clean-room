"""Prompt 117's run of record for REQ-V04 on the device: the record against the solve.

    CFD_CORE_REQUIRED=1 python docs/reports/probe117/device117.py \
        --run DIR/run.h5 --out docs/reports/probe117/records/device_v04.json

The dust scenario's flow state on 80x30 (as tests/test_time_integration.py's
``coarse_raw`` makes it), ``solver.backend: cuda``, solved by a scenario run
that stops at its first transport step, alone on the device and under the
device's lock. The run's ``CoreSolver`` is kept, and its flow state's
convergence record is read back from the run file and compared with the
solver's own series and readings, bit for bit, by this script's own
comparisons. The record holds the bits as hexadecimal so a reader can check
them again.
"""

import argparse
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from src import time_integration  # noqa: E402 -- the repository root is set above
from src.boundary_staggered import StaggeredBoundary  # noqa: E402
from src.config import SimConfig  # noqa: E402
from src.device_lock import hold_for_device  # noqa: E402
from src.io_manager import RunFile  # noqa: E402
from src.mesh import Mesh  # noqa: E402
from src.pressure import PressureCorrector  # noqa: E402
from src.scenarios import ScenarioManager  # noqa: E402
from validation.transport_cases import conservation_keys  # noqa: E402

CONFIGS = ROOT / "configs"


def dust_config() -> SimConfig:
    """The dust scenario on 80x30 on the device, as the tests' coarse grid has it."""
    raw = yaml.safe_load(
        (CONFIGS / "scenario_equipment_dust.yaml").read_text(encoding="utf-8")
    )
    raw["scenario"]["base"] = str(CONFIGS / "clean_room_default.yaml")
    raw["domain"] = {"nx": 80, "ny": 30}
    raw["solver"]["mass_imbalance_tol"] = (
        conservation_keys()["conservation_limit"] * 1.2 * (0.1 * 0.1) / 60.0
    )
    raw["solver"]["backend"] = "cuda"
    return SimConfig.from_dict(raw)


class _StopError(Exception):
    """Ends the run at its first transport step."""


def bits(values: object) -> str:
    """The values' float64 bytes as hexadecimal."""
    return np.asarray(values, dtype="<f8").tobytes().hex()


def main() -> int:
    """Solve, read back, compare, write the record; 0 when every comparison holds."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    arguments = parser.parse_args()
    config = dust_config()
    solvers: list[object] = []
    built = time_integration.steady_solver

    def counted(*args: object, **keys: object) -> object:
        solver = built(*args, **keys)
        solvers.append(solver)
        return solver

    def stop(_step: object) -> None:
        raise _StopError

    arguments.run.unlink(missing_ok=True)
    lock = hold_for_device(say=print)
    started = time.time()
    try:
        time_integration.steady_solver = counted
        try:
            time_integration.run(config, arguments.run, on_step=stop)
        except _StopError:
            pass
        finally:
            time_integration.steady_solver = built
    finally:
        if lock is not None:
            lock.release()
    wall = time.time() - started
    (solver,) = solvers
    stored = RunFile(arguments.run)
    (fingerprint,) = stored.flow_fingerprints()
    record = stored.read_flow_state(fingerprint)
    found = record.convergence
    checkpoint = solver.steady_checkpoint
    kept = solver.rule_readings
    mesh = Mesh(config)
    interval = ScenarioManager(config, mesh).intervals()[0]
    corrector = PressureCorrector(
        mesh, interval.config, StaggeredBoundary(mesh, interval.config)
    )
    cells = corrector.mass_imbalance(record.state.u, record.state.v)
    readings = dict(found.readings)
    checks = {
        "solver is the core's, on the device": type(solver).__name__ == "CoreSolver"
        and getattr(solver, "device_flow", None) is not None,
        "device stages recorded": stored.read_config().device_stages is not None,
        "residual_history bitwise": bits(found.residual_history)
        == bits(solver.residual_history),
        "velocity_steps bitwise": bits(found.velocity_steps)
        == bits(checkpoint.velocity_steps),
        "viscosity_steps bitwise": bits(found.viscosity_steps)
        == bits(checkpoint.viscosity_steps),
        "one residual per outer iteration": len(found.residual_history)
        == record.state.outer
        == len(solver.residual_history),
        "rule name and version": (found.stopping_rule, found.rule_version)
        == (config.stopping_rule, solver.rule_version),
        "stop reason the rule's": record.state.stop_reason
        == solver.stop_reason
        == "error_estimate_and_continuity",
        "estimate the core's last": readings["estimate"] == kept["estimate"][-1],
        "viscosity estimate the core's last": readings["viscosity_estimate"]
        == kept["viscosity_estimate"][-1],
        "worst of the stored faces": readings["worst"] == float(np.abs(cells).max()),
        "absolute sum of the stored faces": readings["absolute_sum"]
        == float(np.abs(cells).sum()),
        "signed sum of the stored faces": readings["signed_sum"] == float(cells.sum()),
        "readings below their tolerances": readings["estimate"]
        < config.iteration_error_tol
        and readings["viscosity_estimate"] < config.iteration_error_tol
        and readings["worst"] < config.mass_imbalance_tol
        and readings["absolute_sum"] / solver.flux_scale < config.iteration_error_tol
        and abs(readings["signed_sum"]) < config.mass_imbalance_tol,
    }
    commit = subprocess.run(
        ["git", "--no-optional-locks", "rev-parse", "--short", "HEAD"],
        cwd=ROOT,
        capture_output=True,
        text=True,
    ).stdout.strip()
    document = {
        "commit": commit or "unknown",
        "machine": platform.node(),
        "backend": config.backend,
        "grid": [config.nx, config.ny],
        "wall_seconds": wall,
        "outer": record.state.outer,
        "stop_reason": record.state.stop_reason,
        "stopping_rule": found.stopping_rule,
        "rule_version": found.rule_version,
        "window": len(found.velocity_steps),
        "readings": readings,
        "first_residual": found.residual_history[0],
        "last_residual": found.residual_history[-1],
        "residual_history_bits_sha": __import__("hashlib")
        .sha256(bytes.fromhex(bits(found.residual_history)))
        .hexdigest(),
        "checks": checks,
    }
    arguments.out.parent.mkdir(parents=True, exist_ok=True)
    arguments.out.write_text(json.dumps(document, indent=1) + "\n", encoding="utf-8")
    for name, held in checks.items():
        print(("PASS " if held else "FAIL ") + name)
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
