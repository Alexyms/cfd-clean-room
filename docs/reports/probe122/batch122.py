"""Prompt 122, section 2: the batch's own record, from its logs and its file.

    python docs/reports/probe122/batch122.py RUNS_LOG SPOTS_JSONL RECORDS          # writes records/batch.json
    python docs/reports/probe122/batch122.py RUNS_LOG SPOTS_JSONL RECORDS --check  # exit 1 if not current

RUNS_LOG is ``results/builder122/runs/runs.log`` (``runs.sh``'s stamps: each
step's start and end on WSL2's clock and on Windows'), SPOTS_JSONL the batch's
``spots.jsonl`` (one line per spot run, its wall seconds on WSL2's
``perf_counter``) and RECORDS the batch file. Written: the file's provenance
(its commit, the flow state its runs read, its frame cadence), the spots and
the capped ones, and the wall times, each named by its clock, with the rate
WSL2's clock ran at against Windows' over the same stretch (prompt 122, 2d).
"""

import json
import sys
from datetime import datetime
from pathlib import Path

import h5py
import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "records" / "batch.json"
TICK = 1e-7  # seconds per Windows tick


def stamps(log: Path) -> list[dict]:
    """Each ``stamp`` line of runs.sh: its label, WSL2's seconds and Windows' seconds."""
    found = []
    for line in log.read_text(encoding="utf-8").splitlines():
        if " wsl " not in line or "windows_ticks" not in line:
            continue
        label, rest = line.split(" wsl ", 1)
        parts = rest.split()
        found.append(
            {
                "label": label,
                "wsl_iso": parts[0],
                "wsl": float(parts[1]),
                "windows": int(parts[3]) * TICK,
            }
        )
    return found


def stretch(found: list[dict], start: str, end: str) -> dict:
    """The last start labelled ``start`` and the first end after it labelled ``end``."""
    first = max(n for n, s in enumerate(found) if s["label"] == start)
    last = next(
        n for n in range(first, len(found)) if found[n]["label"].startswith(end)
    )
    wsl = found[last]["wsl"] - found[first]["wsl"]
    windows = found[last]["windows"] - found[first]["windows"]
    return {
        "from": found[first]["wsl_iso"],
        "to": found[last]["wsl_iso"],
        "wsl_seconds": wsl,
        "windows_seconds": windows,
        "wsl_per_windows": wsl / windows,
        "end": found[last]["label"],
    }


def build(log: Path, spots: Path, records: Path) -> str:
    rows = [json.loads(line) for line in spots.read_text(encoding="utf-8").splitlines()]
    walls = np.array([r["wall_seconds"] for r in rows])
    segments = [len(r["segments"]) for r in rows]
    with h5py.File(records, "r") as handle:
        attrs = handle.attrs
        source = {
            key: (v.decode() if isinstance(v, bytes) else v)
            for key in (
                "commit",
                "flow_fingerprint",
                "flow_stop_reason",
                "flow_rule_version",
                "flow_sha256",
            )
            for v in [attrs[key]]
        }
        source["flow_outer"] = int(attrs["flow_outer"])
        source["flow_rule_version"] = int(source["flow_rule_version"])
        source["output_interval"] = int(attrs["output_interval"])
        spot_count = int(handle["spot_name"].shape[0])
        capped = int(handle["spot_capped"][()].sum())
        frame = handle["spot_frame_interval"][()]
    found = stamps(log)
    record = {
        "source": source,
        "spots": spot_count,
        "capped": capped,
        "frame_interval_median": float(np.median(frame)),
        "spot_runs": len(rows),
        "attempts_above_one": int(sum(r["attempts"] > 1 for r in rows)),
        "segments": {str(n): int(segments.count(n)) for n in sorted(set(segments))},
        "spot_wall_wsl": {
            "clock": "WSL2 perf_counter, the batch's own",
            "sum": float(walls.sum()),
            "median": float(np.median(walls)),
            "min": float(walls.min()),
            "max": float(walls.max()),
        },
        "trial": stretch(
            found, "batch start dust_x380_y200 dust_x510_y200", "batch end"
        ),
        "batch": stretch(found, "batch start ", "batch end"),
        "flow": stretch(found, "flow start", "flow end"),
    }
    record["spot_clock"] = spot_clock(rows, record["batch"]["from"])
    return json.dumps(record, indent=1) + "\n"


def spot_clock(rows: list[dict], batch_from: str) -> dict:
    """Why the spot runs' walls sum past the batch: the trial's spots, and the two clocks.

    A spot's wall is WSL2's ``perf_counter``; its ``finished`` stamp, and the
    batch's own start and end, are WSL2's date clock (whole seconds). The
    spots run one after another (``run_batch`` is one loop in one process),
    so between two ``finished`` stamps the later spot's wall plus the set-up
    between the two is all that passes. Each hour of the batch gives the
    ratio of the walls to the date clock's time between the stamps: below one
    by the set-up where the two clocks agree.
    """
    start = datetime.fromisoformat(batch_from).replace(tzinfo=None)
    since = [
        (datetime.fromisoformat(r["finished"]) - start).total_seconds() for r in rows
    ]
    walls = [r["wall_seconds"] for r in rows]
    trial = [w for w, t in zip(walls, since, strict=True) if t <= 0.0]
    batch = [n for n, t in enumerate(since) if t > 0.0]
    by_hour = []
    for hour in range(int(since[-1] // 3600.0) + 1):
        picked = [
            n for n in batch[1:] if hour * 3600.0 < since[n] <= (hour + 1) * 3600.0
        ]
        if not picked:
            continue
        span = since[picked[-1]] - since[picked[0] - 1]
        by_hour.append(
            {
                "hour": hour,
                "spots": len(picked),
                "walls_per_date_second": sum(walls[n] for n in picked) / span,
            }
        )
    return {
        "trial_spots": len(trial),
        "trial_walls": float(sum(trial)),
        "batch_spots": len(batch),
        "batch_walls": float(sum(walls[n] for n in batch)),
        "batch_date_span": since[batch[-1]],
        "by_hour": by_hour,
    }


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    check = "--check" in args
    log, spots, records = (Path(a) for a in args if a != "--check")
    text = build(log, spots, records)
    if check:
        if OUT.read_text(encoding="utf-8") != text:
            print(f"{OUT} is not what the logs give", file=sys.stderr)
            return 1
        print(f"{OUT} is current")
        return 0
    OUT.write_text(text, encoding="utf-8")
    print(OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
