"""VAL-024's march past its stop: the UMIST outlet cycle of PR 155's CI (prompt 121b).

    python docs/reports/probe121/cycle121.py run TREE OUT.json [T_RUN]
    python docs/reports/probe121/cycle121.py collect RUN_DIR

``run`` solves val024_280x50 from the tree TREE (a ``git archive`` of a commit's
src, validation, configs and scripts) as the suite's fixture does, holds the
march open to T_RUN seconds (default 6) with STEADY_RTOL 0, and records each
step's relative change ``max |new - old| / max new``, its cell, and the inner
solve's sweeps and leftover, through a wrapper on
``TransportSolver.solve_timestep``; no source file is edited. PROBE_TOL,
PROBE_SWEEPS and PROBE_UPWIND override the transport solver's diffusion_tol,
max_diffusion_iter and scheme after it is built (diagnostic probes, not
settings of record). It writes OUT.json and OUT.npy (columns: t, change, row,
column, value over the peak at that cell, then sweeps, leftover, its bound and
whether the solve's stop held). The first runs were made by earlier states of
this script, which wrote the first two or the first five columns only.

``collect`` reads the runs of RUN_DIR named in RUNS and writes
records/cycle.json, which tables121.py reads.

The runner's arithmetic is reproduced under WSL2 by
``NPY_DISABLE_CPU_FEATURES="X86_V4 AVX512_ICL" OPENBLAS_CORETYPE=Haswell
OPENBLAS_NUM_THREADS=4`` with the compiled core hidden
(results/builder121/wsl/nocore): the GitHub runner uses neither AVX-512 nor
the laptop's 24 threads. The NumPy patch CI installed (2.4.6, the pin is
~=2.4.4) gives the laptop's result bit for bit on Windows.
"""

import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RECORD = HERE / "records" / "cycle.json"

# (run file stem, commit, form, what it is). Form: "runner" is WSL2 with the
# runner's arithmetic, "windows" and "wsl" the laptop's own.
RUNS = (
    ("v3_815f171", "815f171", "runner", "main"),
    ("v3_864622c", "864622c", "runner", "rule v6 complete"),
    ("v3_c5fd5bf", "c5fd5bf", "runner", "+ wall cells at the virtual distance"),
    ("v3_856c651", "856c651", "runner", "+ Lai and Nazaroff deposition"),
    ("v3_8879dae", "8879dae", "runner", "the commit before the linearised sink"),
    ("v3_099f393", "099f393", "runner", "+ the held cell's linearised k sink"),
    ("v3_77e3ff0", "77e3ff0", "runner", "head"),
    ("in_77e3ff0_base", "77e3ff0", "runner", "head, inner solve recorded"),
    ("win_77e3ff0", "77e3ff0", "windows", "head"),
    ("wsl_77e3ff0", "77e3ff0", "wsl", "head"),
    ("win246_77e3ff0", "77e3ff0", "windows", "head, NumPy 2.4.6"),
    ("in_77e3ff0_tol1e-12", "77e3ff0", "runner", "head, probe: diffusion_tol 1e-12"),
    ("win_77e3ff0_tol1e-12", "77e3ff0", "windows", "head, probe: diffusion_tol 1e-12"),
    ("in_77e3ff0_upwind", "77e3ff0", "runner", "head, probe: upwind for UMIST"),
)


def run(tree: Path, out: Path, t_run: float) -> None:
    """Solve the case from TREE with the march held open, and record every step."""
    sys.path[:0] = [str(tree), str(tree / "scripts")]
    from src import solver_transport
    from validation import line_source as ls
    from validation.cases import load_preset

    rtol, cap = ls.STEADY_RTOL, ls.TIME_CAP
    rows: list[tuple[float, ...]] = []
    held: dict[str, np.ndarray] = {}
    count = {"steps": 0}
    step_of = solver_transport.TransportSolver.solve_timestep
    init_of = solver_transport.TransportSolver.__init__

    def recording(
        self: solver_transport.TransportSolver,
        field: np.ndarray,
        *args: object,
        **kwargs: object,
    ) -> np.ndarray:
        new = step_of(self, field, *args, **kwargs)
        diff = np.abs(new - field)
        where = int(np.argmax(diff))
        peak = max(float(new.max()), 1e-300)
        count["steps"] += 1
        dt = args[2] if len(args) > 2 else kwargs["dt"]
        rows.append(
            (
                count["steps"] * dt,
                float(diff.flat[where]) / peak,
                float(where // new.shape[1]),
                float(where % new.shape[1]),
                float(new.flat[where]) / peak,
                float(self.last_diffusion_sweeps),
                float(self.last_leftover),
                float(self.last_leftover_bound),
                float(self.diffusion_converged),
            )
        )
        if "cap" not in held and count["steps"] * dt >= cap:
            held["cap"] = np.array(new)
        return new

    def init(
        self: solver_transport.TransportSolver, *args: object, **kwargs: object
    ) -> None:
        init_of(self, *args, **kwargs)
        if os.environ.get("PROBE_TOL"):
            self._tol = float(os.environ["PROBE_TOL"])
        if os.environ.get("PROBE_SWEEPS"):
            self._max_sweeps = int(os.environ["PROBE_SWEEPS"])
        if os.environ.get("PROBE_UPWIND"):
            self._upwind = True

    solver_transport.TransportSolver.solve_timestep = recording
    solver_transport.TransportSolver.__init__ = init
    ls.TIME_CAP, ls.STEADY_RTOL = t_run, 0.0
    started = time.perf_counter()
    sol = ls.solve(load_preset("val024_280x50"))
    table = np.asarray(rows)
    t, h = table[:, 0], table[:, 1]
    below = np.nonzero(h <= rtol)[0]
    in_cap = t < cap + 0.5 * float(sol.march["dt"])
    record = {
        "tree": str(tree),
        "steady_rtol": rtol,
        "time_cap": cap,
        "t_run": t_run,
        "probe": {
            key: os.environ.get(key)
            for key in ("PROBE_TOL", "PROBE_SWEEPS", "PROBE_UPWIND")
        },
        "flow": {key: str(value) for key, value in sol.flow.items()},
        "k_sum": float(np.sum(sol.k)),
        "k_sha": hashlib.sha256(np.ascontiguousarray(sol.k).tobytes()).hexdigest()[:16],
        "dt": float(sol.march["dt"]),
        "steps": len(h),
        "would": {
            "stopped_by": "steady" if below.size and below[0] < in_cap.sum() else "cap",
            "t_stop": float(t[below[0]]) if below.size else None,
            "change_at_cap": float(h[in_cap][-1]),
            "t_cap_step": float(t[in_cap][-1]),
        },
        "cap_vs_end_max_rel": float(
            np.abs(held["cap"] - sol.field).max() / sol.field.max()
        ),
        "score_at_cap": ls.evaluate(sol.mesh, sol.config, sol.k, held["cap"]),
        "score_at_t_run": ls.evaluate(sol.mesh, sol.config, sol.k, sol.field),
        "wall_seconds": time.perf_counter() - started,
    }
    np.save(out.with_suffix(".npy"), table)
    out.write_text(json.dumps(record, indent=1, default=str), encoding="utf-8")


def _near_period(changes: np.ndarray, longest: int = 40) -> tuple[int, float]:
    """The lag under LONGEST at which the series best repeats, and its worst relative miss."""
    misses = [
        float(np.max(np.abs(changes[lag:] - changes[:-lag]) / changes[:-lag]))
        for lag in range(1, longest)
    ]
    best = int(np.argmin(misses))
    return best + 1, misses[best]


def collect(run_dir: Path) -> None:
    """Write records/cycle.json from the runs in RUN_DIR."""
    out = []
    for stem, commit, form, what in RUNS:
        r = json.loads((run_dir / f"{stem}.json").read_text(encoding="utf-8"))
        table = np.load(run_dir / f"{stem}.npy")
        t, h = table[:, 0], table[:, 1]
        after = t > r["time_cap"]
        late = h[after]
        entry = {
            "stem": stem,
            "commit": commit,
            "form": form,
            "what": what,
            "outer_iterations": int(r["flow"]["outer_iterations"]),
            "k_sum": r["k_sum"],
            "dt": r["dt"],
            "steady_at_s": r["would"]["t_stop"],
            "change_at_cap": r["would"]["change_at_cap"],
            "amplitude_after_cap": float(late.max()),
            "least_after_cap": float(late.min()),
            "field_cap_vs_end": r["cap_vs_end_max_rel"],
            "decay_n": r["score_at_cap"]["decay"]["n"],
            "width_ratio_at_cap": {
                str(s["station"]): s["ratio"][0]
                for s in r["score_at_cap"]["stations"]
                if s["scored"]
            },
            "width_change_across_window": {
                str(a["station"]): abs(b["model_sigma_m"] / a["model_sigma_m"] - 1.0)
                for a, b in zip(
                    r["score_at_cap"]["stations"],
                    r["score_at_t_run"]["stations"],
                    strict=True,
                )
            },
        }
        if table.shape[1] >= 5:
            rows, cols = table[after, 2].astype(int), table[after, 3].astype(int)
            entry["cells_after_cap"] = sorted(
                {(int(a), int(b)) for a, b in zip(rows, cols, strict=True)}
            )
            entry["value_over_peak_at_cell"] = [
                float(table[after, 4].min()),
                float(table[after, 4].max()),
            ]
        if table.shape[1] >= 9:
            entry["sweeps_after_cap"] = sorted({int(x) for x in table[after, 5]})
            bound = np.maximum(table[after, 7], 1e-300)
            entry["leftover_over_bound_max"] = float(
                np.max(np.abs(table[after, 6]) / bound)
            )
        if entry["amplitude_after_cap"] > 1e-12:
            period, miss = _near_period(h[after][-3000:])
            entry["near_period_steps"] = period
            entry["near_period_miss"] = miss
        out.append(entry)
    RECORD.write_text(json.dumps({"runs": out}, indent=1) + "\n", encoding="utf-8")
    print(RECORD)


def main() -> None:
    if sys.argv[1] == "run":
        run(
            Path(sys.argv[2]).resolve(),
            Path(sys.argv[3]),
            float(sys.argv[4]) if len(sys.argv) > 4 else 6.0,
        )
    elif sys.argv[1] == "collect":
        collect(Path(sys.argv[2]))
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
