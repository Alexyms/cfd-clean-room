"""Prompt 110's tables and figure: the two layouts against releases they were not chosen on.

Usage, under WSL2 from the repository root (``results/builder110/py.sh``; the run
files' scenario base is a ``/mnt/c/...`` path, which Windows refuses):

    python docs/reports/probe110/tables110.py --write      # tables110.md and the figure
    python docs/reports/probe110/tables110.py --check      # regenerate, compare, exit 1 on any change

``--runs DIR`` and ``--settings FILE`` read the nine runs and the searched layout
from elsewhere, so a planted copy can be checked (``plants110.py``).

Reads the nine dust releases of ``runs110.py`` (``results/builder110/runs/``) and
the door, the breach and the seal of record (``results/builder108/runs/cuda/``),
twelve events of one event each, all on 320x120 with step-resolved cumulative
arrival maps (ADR-015 D); the dust release of record is read only for the
control's comparison (C1), not scored beside its twin. The searched layout is
``configs/display/visualize.yaml``'s (prompt 109), the configured layout the
product file's sensors, and the candidates the product file's placement section
over every scored scenario's configuration (each source's box excluded). Every
score and search is ``src/placement.py``'s; the readings of T5 are the stored
frames' channel sums (``monitor.channel_sum``) at each sensor's cell.

Before any table, each run file's stored scenario must name the event and the
source box its file name says (``configs110.copy_of``), and each other scenario
its own event: a file handed in under another's name is refused there.
"""

import argparse
import difflib
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(HERE))

import configs110  # noqa: E402 -- follows sys.path.insert
import visual_frames as vf  # noqa: E402
from compare_runs import file_differences  # noqa: E402

from src.config import MEAN, SimConfig  # noqa: E402
from src.io_manager import RunFile  # noqa: E402
from src.mesh import SOLID, Mesh  # noqa: E402
from src.monitor import channel_sum, sensor_cells  # noqa: E402
from src.placement import (  # noqa: E402
    MAX_SET_COVER_UNITS,
    STEP_RESOLVED,
    Units,
    arrival_from_run,
    candidates,
    detection_units,
    score,
    search,
)

RUNS = ROOT / "results" / "builder110" / "runs"
OTHERS = ROOT / "results" / "builder108" / "runs" / "cuda"
RECORD = OTHERS / "dust_320x120.h5"
PRODUCT = ROOT / "configs" / "clean_room_default.yaml"
TABLES = HERE / "tables110.md"
FIGURE = ROOT / "docs" / "reports" / "phase7_dust_positions.png"
CONTROL = configs110.run_name(*configs110.CONTROL)
# The other three release events of record and their one event each.
OTHER_EVENTS = {
    "door": ("door_320x120.h5", "door_open"),
    "breach": ("breach_320x120.h5", "panel_breach"),
    "seal": ("seal_320x120.h5", "seal_leak"),
}
# The control's items that may differ from the file of record: the stored
# scenario file and its two hashes (the event's name) and, in the arrival
# record, that name.
CONTROL_DATASETS_ALLOWED = ("config/yaml",)
CONTROL_ATTRIBUTES_ALLOWED = (
    "arrival@event_names",
    "config@sha256",
    "config@restart_sha256",
)
COUNTS = tuple(range(1, 9))
CHANNEL = 0.5e-6  # the plume's and T5's channel, by its lower size edge (m)
CONFIGURED, SEARCHED = "configured", "searched"
# Prediction (e), the orchestrator's backward maps (prompt 110): the 0.5 um
# channel over its limit while each release is on; 0 means below 0.01. The
# columns are the configured sensors, then P1 to P4, the searched layout's
# sensors in visualize.yaml's order.
PREDICTED_E = {
    "1.6": (41, 0, 0, 0, 0, 0, 0, 0),
    "2.1": (24, 0, 0, 0, 0, 0, 0, 0),
    "3.3": (0, 0, 0, 0, 0, 0, 100, 0),
    "3.8": (0, 0, 0, 0, 0, 0, 54, 450),
    **{p: (0,) * 8 for p in ("4.3", "5.1", "5.4", "6.5", "7.4")},
}
E_FACTOR = 2.0
# The path table of prompt 110: the side the plume leaves its tool by, and the
# x range it comes down at (None for the release into the hood's exhaust).
PREDICTED_PATH = {
    "1.6": ("left", (0.9, 1.2)),
    "2.1": ("left", (0.9, 1.2)),
    "3.3": ("left", (2.8, 3.0)),
    "4.3": ("right", (4.5, 4.7)),
    "5.1": ("right", (5.6, 5.9)),
    "5.4": ("right", (5.6, 5.9)),
    "6.5": ("left", (6.2, 6.3)),
    "7.4": ("right", None),
}
# Predictions (a) to (d).
PREDICTED_A = {"3.3", "3.8", "door", "breach", "seal"}
PREDICTED_B = {"1.6", "2.1"}
PREDICTED_C = 9
PREDICTED_D = 7
# The figure: a hue per tool (the reference palette's first four categorical
# slots, checked by the dataviz validator), a line style per position on it.
TOOL_COLOURS = {
    "server_rack": "#257de0",
    "litho_tool": "#f47230",
    "etch_chamber": "#00b894",
    "hood_bench": "#f2a600",
}
STYLES = ("solid", "dashed", "dotted")
# T7: the release whose plume leaves its tool by both sides, the rows above the
# tool's top read for the dividing line (m), and the time the spreading is read over (s).
EXCEPTION = "dust_x510_y200"
DIVIDE_ABOVE = 0.15
SPREAD_SECONDS = 1.0


def position(name: str) -> tuple[float, float]:
    """A dust run's box corner (x, y), metres, from its name (dust_x<cm>_y<cm>)."""
    x, y = (int(part[1:]) / 100 for part in name.split("_")[1:])
    return x, y


def fmt(value: float, digits: int = 3) -> str:
    """A latency or distance, or 'never' for an infinity."""
    return "never" if math.isinf(value) else f"{value:.{digits}f}"


class Study:
    """Everything the tables read, loaded once.

    Parameters
    ----------
    runs : Path
        The directory of the nine runs.
    settings : Path
        The renderer's settings, for the searched layout.
    """

    def __init__(self, runs: Path, settings: Path) -> None:
        self.runs = runs
        self.paths: dict[str, Path] = {}
        self.labels: dict[str, str] = {}
        dust = sorted(configs110.names(), key=lambda n: position(n)[0])
        for name in dust:
            self.paths[name] = runs / f"{name}.h5"
            self.labels[name] = configs110.label(name)
        for key, (stem, _) in OTHER_EVENTS.items():
            self.paths[key] = OTHERS / stem
            self.labels[key] = key
        self.dust = tuple(dust)
        self.mappings = {
            n: RunFile(p).read_config().mapping for n, p in self.paths.items()
        }
        self._check_identity()
        self.configs = {n: SimConfig.from_dict(m) for n, m in self.mappings.items()}
        first = self.configs[self.dust[0]]
        self.mesh = Mesh(first)
        self.live = self.mesh.cell_type != SOLID
        self.arrivals = {n: arrival_from_run(p) for n, p in self.paths.items()}
        for name, arrival in self.arrivals.items():
            if arrival.resolution != STEP_RESOLVED:
                raise SystemExit(
                    f"{name}'s maps are not step-resolved: {arrival.fallback}"
                )
        self.units: Units = detection_units(self.arrivals)
        self.channels = len(first.particle_sizes)
        self.k = vf.class_of(first, CHANNEL)
        self.members = first.channel_classes()[self.k]
        self.limit = float(first.class_thresholds("the plume's channel")[self.k])

        product = yaml.safe_load(PRODUCT.read_text(encoding="utf-8"))
        product_config = SimConfig.from_dict(product)
        self.spec = product_config.placement
        loaded = vf.load_settings(settings)
        searched = dict(product)
        searched["sensors"] = [
            {"name": s.name, "x": s.x, "y": s.y} for s in loaded.searched
        ]
        searched_config = SimConfig.from_dict(searched)
        self.layouts = {
            CONFIGURED: (
                tuple(s.name for s in product_config.sensors),
                sensor_cells(product_config, self.mesh),
            ),
            SEARCHED: (
                tuple(s.name for s in loaded.searched),
                sensor_cells(searched_config, self.mesh),
            ),
        }
        self.pool = candidates(
            self.mesh,
            list(self.configs.values()),
            self.spec.mount,
            self.spec.standoff,
            stand_height=self.spec.stand_height,
        )

    def _check_identity(self) -> None:
        """Refuse a run file whose stored scenario is not the one its name says."""
        for name, mapping in self.mappings.items():
            events = mapping["scenario"]["events"]
            if name in OTHER_EVENTS:
                want = OTHER_EVENTS[name][1]
                if len(events) != 1 or events[0]["name"] != want:
                    raise SystemExit(
                        f"{self.paths[name]} does not hold the event {want}"
                    )
                continue
            x, y = position(name)
            want_box = configs110.copy_of(x, y)["scenario"]["events"][0]["source"]
            (event,) = events
            box = {
                k: event["source"][k] for k in ("x_start", "x_end", "y_start", "y_end")
            }
            if event["name"] != name or any(
                not math.isclose(box[k], want_box[k], abs_tol=1e-12) for k in box
            ):
                raise SystemExit(
                    f"{self.paths[name]} holds the event {event['name']} over {box}, "
                    f"not {name}'s: a run file handed in under another's name"
                )

    # -- per event --------------------------------------------------------

    def event_rows(self, name: str) -> list[int]:
        """The unit indices of a scenario's event, one per channel."""
        return [u for u, label in enumerate(self.units.labels) if label[0] == name]

    def first_alarms(self, cells: tuple[tuple[int, int], ...], name: str) -> np.ndarray:
        """[channels] the layout's first alarm on the event, seconds after its onset."""
        rows = self.event_rows(name)
        picked = np.stack(
            [self.units.latencies[rows][:, j, i] for j, i in cells], axis=1
        )
        return picked.min(axis=1)

    def detected(self, cells: tuple[tuple[int, int], ...]) -> dict[str, np.ndarray]:
        """Scenario to its channels' first alarms under a layout."""
        return {name: self.first_alarms(cells, name) for name in self.paths}

    def plume(self, name: str) -> np.ndarray:
        """[ny, nx] bool: the cells whose 0.5 um channel ever reaches its limit."""
        return np.isfinite(self.arrivals[name].maps[0, self.k])

    def centre(self, cell: tuple[int, int]) -> tuple[float, float]:
        """A cell's centre, metres."""
        j, i = cell
        return float(self.mesh.xc[i]), float(self.mesh.yc[j])

    def distance(self, cell: tuple[int, int], mask: np.ndarray) -> float:
        """From a cell's centre to the nearest centre of a cell of MASK, metres."""
        jj, ii = np.nonzero(mask)
        if jj.size == 0:
            return math.inf
        x, y = self.centre(cell)
        return float(np.hypot(self.mesh.xc[ii] - x, self.mesh.yc[jj] - y).min())


# ---------------------------------------------------------------------------
# The tables


def table_c1(study: Study) -> str:
    """C1: the control against the file of record."""
    found = file_differences(RECORD, study.paths[CONTROL])
    with h5py.File(RECORD, "r") as handle:
        compared: list[str] = []
        handle.visititems(
            lambda n, o: compared.append(n) if isinstance(o, h5py.Dataset) else None
        )
    datasets = [d for d in found.datasets if d not in CONTROL_DATASETS_ALLOWED]
    attributes = [a for a in found.attributes if a not in CONTROL_ATTRIBUTES_ALLOWED]
    unexpected = [*found.only_first, *found.only_second, *datasets, *attributes]
    groups = sorted({n.split("/")[0] for n in compared})
    lines = [
        "### C1. The control (the release at 3.8, run again) against the file of record, "
        "results/builder108/runs/cuda/dust_320x120.h5, byte for byte "
        "(compare_runs.file_differences)",
        "",
        "| Item | Value |",
        "|---|---|",
        f"| Datasets in the file of record | {len(compared)} |",
        f"| Groups read | {', '.join(groups)} |",
        f"| Datasets only in one file | {len(found.only_first) + len(found.only_second)} |",
        f"| Datasets whose bytes differ | {', '.join(found.datasets) or 'none'} |",
        f"| Attributes that differ | {', '.join(found.attributes) or 'none'} |",
        f"| Run-record attributes that differ (allowed) | {', '.join(found.allowed) or 'none'} |",
        f"| Measured attributes that differ (times, not read) | {found.measured} |",
        f"| Expected differences | {', '.join(CONTROL_DATASETS_ALLOWED + CONTROL_ATTRIBUTES_ALLOWED)} (the event's name) |",
        f"| Equal in every field, budget, sensor reading and arrival map | {'no: ' + ', '.join(unexpected) if unexpected else 'yes'} |",
    ]
    return "\n".join(lines)


def table_t1(study: Study, results: dict) -> str:
    """T1: per event and layout, each channel's first alarm."""
    head = " | ".join(f"ch {k}" for k in range(study.channels))
    lines = [
        "### T1. Per event and layout, each channel's first alarm, seconds after the onset "
        "(channel k: class k and every larger class; ch 0 is 0.1 um, ch 2 0.5 um, ch 4 5 um)",
        "",
        f"| Event | Layout | {head} | Detected |",
        "|---|---|" + "---|" * study.channels + "---|",
    ]
    for name in study.paths:
        for layout in (CONFIGURED, SEARCHED):
            alarms = results[layout][name]
            hit = np.isfinite(alarms)
            if hit.all():
                verdict = "yes"
            elif hit.any():
                verdict = "partial: ch " + ", ".join(
                    str(k) for k in np.flatnonzero(hit)
                )
            else:
                verdict = "no"
            cells = " | ".join(fmt(a) for a in alarms)
            lines.append(
                f"| {event_title(study, name)} | {layout} | {cells} | {verdict} |"
            )
    lines += [
        "",
        "| Layout | Events detected (all five channels) | Partial | Worst (s) | Mean (s) | Units undetected of "
        f"{len(study.units.labels)} |",
        "|---|---|---|---|---|---|",
    ]
    for layout in (CONFIGURED, SEARCHED):
        names, cells = study.layouts[layout]
        full = [
            study.labels[n]
            for n in study.paths
            if np.isfinite(results[layout][n]).all()
        ]
        part = [
            study.labels[n]
            for n in study.paths
            if np.isfinite(results[layout][n]).any()
            and not np.isfinite(results[layout][n]).all()
        ]
        s = score(study.units, cells)
        lines.append(
            f"| {layout} ({', '.join(names)}) | {len(full)}: {', '.join(full) or '-'} | "
            f"{', '.join(part) or 'none'} | {fmt(s.worst)} | {s.mean:.3f} | {s.undetected} |"
        )
    lines += [
        "",
        "The mean caps an undetected unit at its run's end less its onset (ADR-015 D): 110 s "
        "for a 120 s run, 50 s for the door's 60 s run.",
    ]
    return "\n".join(lines)


def event_title(study: Study, name: str) -> str:
    """An event's row label."""
    if name in OTHER_EVENTS:
        return name
    return f"dust at {study.labels[name]}"


def table_t2(study: Study) -> str:
    """T2: the candidates and the units none reaches."""
    pool = study.pool
    table = study.units.latencies[:, pool[:, 0], pool[:, 1]]
    reached = np.isfinite(table).any(axis=1)
    missed = [
        lab for lab, hit in zip(study.units.labels, reached, strict=True) if not hit
    ]
    per_event = []
    for name in study.paths:
        rows = study.event_rows(name)
        counts = np.isfinite(table[rows]).sum(axis=1)
        per_event.append(
            f"| {event_title(study, name)} | "
            + " | ".join(str(int(c)) for c in counts)
            + " |"
        )
    head = " | ".join(f"ch {k}" for k in range(study.channels))
    lines = [
        "### T2. The candidates: the product file's placement section (mount "
        f"{', '.join(study.spec.mount)}; standoff {study.spec.standoff} m; stand band "
        f"{study.spec.stand_height[0]} to {study.spec.stand_height[1]} m), over all twelve "
        "scenarios' configurations, so each source's box and its standoff are excluded",
        "",
        "| Item | Value |",
        "|---|---|",
        f"| Candidate cells | {len(pool)} |",
        f"| Units (event, channel) | {len(study.units.labels)} |",
        f"| Units no candidate reaches | {len(missed)}: {', '.join(f'{event_title(study, s)} ch {k}' for s, _, k in missed) or 'none'} |",
        "",
        "Per event and channel, the candidates that ever alarm:",
        "",
        f"| Event | {head} |",
        "|---|" + "---|" * study.channels,
        *per_event,
    ]
    return "\n".join(lines)


def searches(study: Study) -> dict[int, object]:
    """The mean rule's layout per count."""
    return {n: search(study.units, study.pool, n, MEAN) for n in COUNTS}


def table_t3(study: Study, found: dict) -> str:
    """T3: the mean rule's search, 1 to 8 sensors."""
    lines = [
        "### T3. placement.search under the mean rule (greedy with one-sensor exchanges above "
        "two sensors, every pair at two, the argmin at one), 1 to 8 sensors, over the "
        f"{len(study.units.labels)} units. The worst-case rule is not used: "
        f"{len(study.units.labels)} units are above MAX_SET_COVER_UNITS ({MAX_SET_COVER_UNITS}). "
        "Above two sensors these are what the greedy found, so the fewest sensors that "
        "detect a given set of events could be smaller, not larger",
        "",
        "| Sensors | Method | Cell centres (x, y), m | Events detected (all five channels) | "
        "Events missed or partial | Worst first alarm (s) | Mean first alarm (s) | Units undetected |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for n, layout in found.items():
        cells = layout.cells
        alarms = study.detected(cells)
        full = [n2 for n2 in study.paths if np.isfinite(alarms[n2]).all()]
        rest = [study.labels[n2] for n2 in study.paths if n2 not in full]
        centres = ", ".join(f"({x:.3f}, {y:.3f})" for x, y in map(study.centre, cells))
        lines.append(
            f"| {n} | {layout.method} | {centres} | {len(full)} | {', '.join(rest) or 'none'} | "
            f"{fmt(layout.score.worst)} | {layout.score.mean:.3f} | {layout.score.undetected} |"
        )
    lines += [
        "",
        "The worst and the mean are over the units some candidate reaches (T2), the mean "
        "capping an undetected unit at its run's end less its onset.",
    ]
    return "\n".join(lines)


def table_t4(study: Study) -> str:
    """T4: each layout's nearest sensor to each event's plume."""
    lines = [
        "### T4. The distance from each layout's sensors to each event's plume, the cells whose "
        "0.5 um channel ever reaches its limit (the step-resolved arrival map), centre to "
        "centre; 0 where a sensor's cell is in the plume",
        "",
        "| Event | Plume cells | Source cells in the plume | Configured: nearest | m | "
        "Searched: nearest | m |",
        "|---|---|---|---|---|---|---|",
    ]
    for name in study.paths:
        plume = study.plume(name)
        row = [
            event_title(study, name),
            str(int(plume.sum())),
            source_share(study, name, plume),
        ]
        for layout in (CONFIGURED, SEARCHED):
            names, cells = study.layouts[layout]
            d = [study.distance(c, plume) for c in cells]
            best = int(np.argmin(d))
            row += [names[best], f"{d[best]:.3f}"]
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def source_share(study: Study, name: str, plume: np.ndarray) -> str:
    """For a dust release, its box's live cells in the plume, of all; '-' otherwise."""
    if name in OTHER_EVENTS:
        return "-"
    box = box_mask(study, name)
    return f"{int((box & plume).sum())} of {int(box.sum())}"


def box_mask(study: Study, name: str) -> np.ndarray:
    """[ny, nx] bool: the live cells whose centres lie in a release's box."""
    source = study.mappings[name]["scenario"]["events"][0]["source"]
    xs = (study.mesh.xc > source["x_start"]) & (study.mesh.xc < source["x_end"])
    ys = (study.mesh.yc > source["y_start"]) & (study.mesh.yc < source["y_end"])
    return ys[:, None] & xs[None, :] & study.live


def readings(study: Study, name: str) -> np.ndarray:
    """[sensors] each sensor's highest 0.5 um channel reading over its limit while the release is on."""
    event = study.mappings[name]["scenario"]["events"][0]
    start, end = float(event["start"]), float(event["start"]) + float(event["duration"])
    cells = [*study.layouts[CONFIGURED][1], *study.layouts[SEARCHED][1]]
    with h5py.File(study.paths[name], "r") as handle:
        times = handle["transport/times"][()]
        on = (times >= start) & (times <= end)
        values = {}
        for c in study.members:
            data = handle[f"transport/C_{c}"]
            values[c] = np.stack([data[:, j, :][:, i] for j, i in cells], axis=1)[on]
    return channel_sum(values, study.members).max(axis=0) / study.limit


def table_t5(study: Study) -> tuple[str, bool, list[str], str]:
    """T5: the run's readings beside prediction (e)'s, each cell's verdict, and the largest miss held."""
    names = [
        *study.layouts[CONFIGURED][0],
        *(f"P{n + 1}" for n in range(len(study.layouts[SEARCHED][0]))),
    ]
    lines = [
        "### T5. Per release and sensor, the run's highest 0.5 um channel reading over its "
        "limit on the stored frames while the release is on (10 to 40 s, frames about 0.36 s "
        "apart), beside prediction (e)'s (0 means below 0.01). P1 to P4: "
        + ", ".join(study.layouts[SEARCHED][0])
        + f". A cell holds where a predicted value above 1 is within a factor of {E_FACTOR:g} "
        "of the run's and a predicted 0 stays below the limit (1)",
        "",
        "| Release | " + " | ".join(names) + " |",
        "|---|" + "---|" * len(names),
    ]
    failed: list[str] = []
    # (factor, release, sensor, run, predicted) for each predicted value above 1 that holds.
    held: list[tuple[float, str, str, float, int]] = []
    for name in study.dust:
        label = study.labels[name]
        run = readings(study, name)
        predicted = PREDICTED_E[label]
        cells = []
        for s, (r, p) in enumerate(zip(run, predicted, strict=True)):
            # A predicted 0 holds while the run stays below the limit.
            ok = p / E_FACTOR <= r <= p * E_FACTOR if p > 1 else r < 1.0
            if ok and p > 1:
                held.append((max(r / p, p / r), label, names[s], float(r), p))
            if not ok:
                failed.append(f"{label} at {names[s]} (run {r:.3g}, predicted {p})")
            cells.append(f"{r:.3g} / {p}{'' if ok else ' FAILS'}")
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    lines += ["", "Each cell: the run's value / the predicted value."]
    largest = "none"
    if held:
        factor, label, sensor, r, p = max(held)
        largest = (
            f"{label} m at {sensor}, {r:.3g} measured against {p} predicted "
            f"(a factor of {factor:.2f})"
        )
    return "\n".join(lines), not failed, failed, largest


def tool_of(study: Study, name: str) -> object:
    """The obstacle a release's box sits on."""
    source = study.mappings[name]["scenario"]["events"][0]["source"]
    for obstacle in study.configs[name].obstacles:
        if obstacle.x_start <= source["x_start"] and source["x_end"] <= obstacle.x_end:
            return obstacle
    raise SystemExit(f"{name}'s box is over no obstacle")


def segments(xs: np.ndarray, hit: np.ndarray, dx: float) -> list[tuple[float, float]]:
    """The x extents (cell faces) of the runs of True in HIT along a row."""
    out = []
    i = 0
    while i < hit.size:
        if hit[i]:
            j = i
            while j + 1 < hit.size and hit[j + 1]:
                j += 1
            out.append((float(xs[i] - dx / 2), float(xs[j] + dx / 2)))
            i = j + 1
        else:
            i += 1
    return out


def table_t6(study: Study) -> tuple[str, list[str]]:
    """T6: each release's plume at its tool's mid-height, against the path table."""
    lines = [
        "### T6. Each release's path: the 0.5 um plume's extent along the row at half its "
        "tool's height, beside prompt 110's path table (the side it leaves its tool by and "
        "the x range it comes down at)",
        "",
        "| Release | Tool | Row (y, m) | Plume at that row, x (m) | Predicted | Left of the tool | "
        "Right of the tool | At the hood's exhaust | As predicted |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    contradictions: list[str] = []
    xc, yc = study.mesh.xc, study.mesh.yc
    dx = float(xc[1] - xc[0])
    exhaust = study.configs[study.dust[0]].boundaries["hood_exhaust"]
    for name in study.dust:
        label = study.labels[name]
        tool = tool_of(study, name)
        plume = study.plume(name)
        y = 0.5 * (tool.y_start + tool.y_end)
        j = int(np.argmin(np.abs(yc - y)))
        runs = segments(xc, plume[j], dx)
        left = any(b <= tool.x_start + 1e-9 for _, b in runs)
        right = any(a >= tool.x_end - 1e-9 for a, _ in runs)
        rows = (yc > exhaust.y_start) & (yc < exhaust.y_end)
        at_exhaust = bool(plume[rows, -1].any())
        predicted = PREDICTED_PATH.get(label)
        if predicted is None:
            verdict, said = "-", "- (the control; not in the table)"
        else:
            side, span = predicted
            other = right if side == "left" else left
            own = left if side == "left" else right
            if span is None:
                ok = at_exhaust and not other
                said = f"{side}, into the hood's exhaust"
            else:
                overlap = any(a < span[1] and b > span[0] for a, b in runs)
                ok = own and overlap and not other
                said = f"{side}, down at x {span[0]} to {span[1]}"
            verdict = "yes" if ok else "no"
            if not ok:
                contradictions.append(
                    f"{label}: predicted {said}; measured at y {yc[j]:.3f} "
                    f"{', '.join(f'{a:.3f}-{b:.3f}' for a, b in runs) or 'none'}"
                )
        lines.append(
            f"| {label} | {tool.name} | {yc[j]:.3f} | "
            f"{', '.join(f'{a:.3f} to {b:.3f}' for a, b in runs) or 'none'} | {said} | "
            f"{'yes' if left else 'no'} | {'yes' if right else 'no'} | "
            f"{'yes' if at_exhaust else 'no'} | {verdict} |"
        )
    return "\n".join(lines), contradictions


def table_t7(study: Study) -> str:
    """T7: the release at 5.1 m, where the air divides, the spreading and the left branch."""
    name = EXCEPTION
    tool = tool_of(study, name)
    run = RunFile(study.paths[name])
    (fingerprint,) = run.flow_fingerprints()
    state = run.read_flow_state(fingerprint).state
    xf, yc, xc = study.mesh.x, study.mesh.yc, study.mesh.xc
    on_top = (xf >= tool.x_start - 1e-9) & (xf <= tool.x_end + 1e-9)
    lines = [
        "### T7. The release at 5.1 m: where the air divides on the etch chamber's top "
        "(the stored u_faces, the run's one flow state, between the chamber's edges), the "
        "eddy diffusivity over the release box (nu_t over the turbulent Schmidt number), and "
        "the plume's branch down the chamber's left side",
        "",
        "| Row (y, m) | u changes sign between faces at x (m) | u at the left edge, m/s | "
        "u at the right edge, m/s |",
        "|---|---|---|---|",
    ]
    rows = np.flatnonzero((yc > tool.y_end) & (yc < tool.y_end + DIVIDE_ABOVE))
    faces = xf[on_top]
    for j in rows:
        u = state.u[j, on_top]
        flips = np.flatnonzero(np.diff(np.sign(u)) != 0)
        where = (
            ", ".join(f"{faces[k]:.3f} to {faces[k + 1]:.3f}" for k in flips)
            or "none (one direction throughout)"
        )
        lines.append(f"| {yc[j]:.4f} | {where} | {u[0]:.4f} | {u[-1]:.4f} |")
    box = box_mask(study, name)
    schmidt = float(study.configs[name].transport.turbulent_schmidt)
    diffusivity = state.nu_t[box] / schmidt
    spread = math.sqrt(2.0 * float(diffusivity.mean()) * SPREAD_SECONDS)
    source = study.mappings[name]["scenario"]["events"][0]["source"]
    plume = study.plume(name)
    below = yc[:, None] < tool.y_end
    gap_left = max(
        (o.x_end for o in study.configs[name].obstacles if o.x_end <= tool.x_start),
        default=float(xf[0]),
    )
    left = plume & below & (xc[None, :] > gap_left) & (xc[None, :] < tool.x_start)
    right = plume & below & (xc[None, :] > tool.x_end)
    onset = float(study.arrivals[name].onsets[0])
    arrival = study.arrivals[name].maps[0, study.k] - onset
    peaks = peak_ratios(study, name, (left, right))
    jj, ii = np.nonzero(left)
    dx = float(xf[1] - xf[0])
    lines += [
        "",
        "| Item | Value |",
        "|---|---|",
        f"| The release box's left edge, m | {source['x_start']} |",
        f"| Eddy diffusivity over the box, m2/s: mean (least, most) | "
        f"{diffusivity.mean():.2e} ({diffusivity.min():.2e}, {diffusivity.max():.2e}) |",
        f"| Spreading in {SPREAD_SECONDS:g} s, sqrt(2 D t), m | {spread:.3f} |",
        f"| Plume cells below the top, left of the chamber (gap {gap_left} to "
        f"{tool.x_start} m) | {int(left.sum())} of {int(plume.sum())} |",
        f"| Plume cells below the top, right of the chamber | {int(right.sum())} |",
        f"| The left branch's extent, m | x {xc[ii].min() - dx / 2:.3f} to "
        f"{xc[ii].max() + dx / 2:.3f}, y {yc[jj].min() - dx / 2:.3f} to "
        f"{yc[jj].max() + dx / 2:.3f} |",
        f"| The left branch's first arrival, s after the onset: anywhere, at its lowest row | "
        f"{np.nanmin(arrival[left]):.2f}, {np.nanmin(arrival[jj.min(), ii[jj == jj.min()]]):.2f} |",
        f"| Highest 0.5 um reading over its limit, any stored frame: left branch, right | "
        f"{peaks[0]:.3g}, {peaks[1]:.3g} |",
    ]
    return "\n".join(lines)


def peak_ratios(study: Study, name: str, masks: tuple[np.ndarray, ...]) -> list[float]:
    """Per mask, the highest 0.5 um channel reading over its limit on any stored frame."""
    values: dict[int, list[np.ndarray]] = {}
    with h5py.File(study.paths[name], "r") as handle:
        for c in study.members:
            data = handle[f"transport/C_{c}"][()]
            values[c] = [data[:, m] for m in masks]
    out = []
    for n in range(len(masks)):
        channel = channel_sum({c: values[c][n] for c in study.members}, study.members)
        out.append(float(channel.max()) / study.limit)
    return out


def table_s(
    study: Study,
    results: dict,
    found: dict,
    e_holds: bool,
    e_failed: list[str],
    largest: str,
) -> str:
    """S: predictions (a) to (e) scored from the tables."""

    def full(layout: str) -> set[str]:
        return {
            study.labels[n]
            for n in study.paths
            if np.isfinite(results[layout][n]).all()
        }

    def anyhit(layout: str) -> set[str]:
        return {
            study.labels[n]
            for n in study.paths
            if np.isfinite(results[layout][n]).any()
        }

    a_full, a_any = full(SEARCHED), anyhit(SEARCHED)
    b_full, b_any = full(CONFIGURED), anyhit(CONFIGURED)
    a = a_full == PREDICTED_A and a_any == PREDICTED_A
    b = b_full == PREDICTED_B and b_any == PREDICTED_B
    counts = {
        n: sum(np.isfinite(v).all() for v in study.detected(lay.cells).values())
        for n, lay in found.items()
    }
    c = counts[4] == PREDICTED_C
    all_at = [n for n, k in counts.items() if k == len(study.paths)]
    fewest = min(all_at) if all_at else None
    d = fewest == PREDICTED_D

    def listed(s: set[str]) -> str:
        return ", ".join(sorted(s, key=_order)) or "none"

    rows = [
        (
            "(a)",
            "searched: 3.3, 3.8, door, breach, seal in all five channels; no other in any",
            f"all five: {listed(a_full)}; any channel: {listed(a_any)}",
            a,
        ),
        (
            "(b)",
            "configured: 1.6 and 2.1 in all five channels; no other in any",
            f"all five: {listed(b_full)}; any channel: {listed(b_any)}",
            b,
        ),
        (
            "(c)",
            f"the greedy's four detect {PREDICTED_C} of 12",
            f"{counts[4]} of 12",
            c,
        ),
        (
            "(d)",
            f"{PREDICTED_D} is the fewest sensors at which the greedy detects all 12",
            (f"{fewest}" if fewest is not None else f"none of 1 to {max(COUNTS)}")
            + " (events detected per count: "
            + ", ".join(f"{n}: {k}" for n, k in counts.items())
            + ")",
            d,
        ),
        (
            "(e)",
            f"T5: every predicted value above 1 within a factor of {E_FACTOR:g}, every 0 below the limit",
            "every cell holds" if e_holds else "fails at " + "; ".join(e_failed),
            e_holds,
        ),
    ]
    lines = [
        "### S. Predictions (a) to (e), scored from T1, T3 and T5",
        "",
        "| Prediction | Predicted | Measured | Verdict |",
        "|---|---|---|---|",
    ]
    for key, said, got, ok in rows:
        lines.append(f"| {key} | {said} | {got} | {'HOLDS' if ok else 'FAILS'} |")
    lines += [
        "",
        f"The largest miss inside prediction (e)'s factor of {E_FACTOR:g}: {largest}.",
    ]
    return "\n".join(lines)


def _order(label: str) -> tuple[int, float]:
    """Positions by x, then the door, the breach and the seal."""
    try:
        return (0, float(label))
    except ValueError:
        return (1, list(OTHER_EVENTS).index(label))


def build(study: Study) -> tuple[str, list[str]]:
    """Every table, as the markdown file holds them, and the path contradictions."""
    results = {
        layout: study.detected(cells) for layout, (_, cells) in study.layouts.items()
    }
    found = searches(study)
    t5, e_holds, e_failed, largest = table_t5(study)
    t6, contradictions = table_t6(study)
    blocks = [
        "# Prompt 110: the tables",
        "Generated by docs/reports/probe110/tables110.py from the run files; "
        "`--check` regenerates and compares. Do not edit by hand.",
        table_c1(study),
        table_t1(study, results),
        table_t2(study),
        table_t3(study, found),
        table_t4(study),
        t5,
        t6,
        table_t7(study),
        table_s(study, results, found, e_holds, e_failed, largest),
    ]
    return "\n\n".join(blocks) + "\n", contradictions


# ---------------------------------------------------------------------------
# The figure


def draw(study: Study, path: Path) -> None:
    """The room, each release's 0.5 um plume outline, and the two layouts' markers."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import visualize
    from matplotlib.colors import ListedColormap
    from matplotlib.lines import Line2D
    from matplotlib.patches import Rectangle

    mesh = study.mesh
    x0, x1, y0, y1 = (
        float(mesh.x[0]),
        float(mesh.x[-1]),
        float(mesh.y[0]),
        float(mesh.y[-1]),
    )
    fig, ax = plt.subplots(figsize=(12.8, 5.6), dpi=visualize.DPI)
    solid = np.where(study.live, np.nan, 1.0)
    ax.imshow(
        solid,
        origin="lower",
        extent=(x0, x1, y0, y1),
        cmap=ListedColormap([visualize.SOLID_COLOUR]),
        interpolation="nearest",
        zorder=1,
    )
    for obstacle in study.configs[study.dust[0]].obstacles:
        ax.text(
            0.5 * (obstacle.x_start + obstacle.x_end),
            0.5 * (obstacle.y_start + obstacle.y_end),
            visualize._pretty(obstacle.name),
            ha="center",
            va="center",
            color="white",
            fontsize=visualize.SMALL_PT - 2,
            rotation=90 if obstacle.x_end - obstacle.x_start < 0.9 else 0,
            zorder=4,
        )
    # The renderer's own bars for the supply, the outlets and the door, drawn by
    # its method on a stand-in holding the two things it reads.
    stand_in = SimpleNamespace(
        scenario=SimpleNamespace(
            config=study.configs[study.dust[0]], x_faces=mesh.x, y_faces=mesh.y
        )
    )
    visualize.FrameRenderer._draw_boundaries(stand_in, ax)

    per_tool: dict[str, int] = {}
    handles = []
    for name in study.dust:
        tool = tool_of(study, name)
        n = per_tool.get(tool.name, 0)
        per_tool[tool.name] = n + 1
        colour, style = TOOL_COLOURS[tool.name], STYLES[n % len(STYLES)]
        plume = study.plume(name).astype(float)
        ax.contour(
            mesh.xc,
            mesh.yc,
            plume,
            levels=[0.5],
            colors=[colour],
            linewidths=2.0,
            linestyles=[style],
            zorder=3,
        )
        source = study.mappings[name]["scenario"]["events"][0]["source"]
        ax.add_patch(
            Rectangle(
                (source["x_start"], source["y_start"]),
                source["x_end"] - source["x_start"],
                source["y_end"] - source["y_start"],
                facecolor=colour,
                edgecolor=visualize.EDGE,
                linewidth=0.8,
                zorder=5,
            )
        )
        ax.text(
            0.5 * (source["x_start"] + source["x_end"]),
            source["y_end"] + 0.05,
            study.labels[name],
            ha="center",
            va="bottom",
            fontsize=visualize.SMALL_PT - 3,
            color="#1a1a1a",
            zorder=7,
            bbox=dict(facecolor="white", alpha=0.8, edgecolor="none", pad=0.8),
        )
        handles.append(
            Line2D(
                [],
                [],
                color=colour,
                linestyle=style,
                linewidth=2.0,
                label=f"release at {study.labels[name]} m",
            )
        )
    for layout, marker in (
        (CONFIGURED, visualize.MARKERS[vf.CONFIGURED]),
        (SEARCHED, visualize.MARKERS[vf.SEARCHED]),
    ):
        _, cells = study.layouts[layout]
        xy = np.array([study.centre(c) for c in cells])
        ax.scatter(
            xy[:, 0],
            xy[:, 1],
            s=110,
            marker=marker,
            facecolors=visualize.OFF_FILL,
            edgecolors=visualize.EDGE,
            linewidths=1.8,
            zorder=6,
            clip_on=False,
        )
        handles.append(
            Line2D(
                [],
                [],
                marker=marker,
                linestyle="none",
                markersize=10,
                markerfacecolor=visualize.OFF_FILL,
                markeredgecolor=visualize.EDGE,
                markeredgewidth=1.8,
                label=f"{layout} layout",
            )
        )
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_aspect("equal")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_title(
        "Where each of nine 30 s dust releases reaches the 0.5 um limit, "
        "and the two sensor layouts (320x120, 2D slice)",
        fontsize=12,
        pad=16,  # clear of the supply's bar above the room
    )
    ax.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.12),
        ncol=4,
        frameon=False,
        fontsize=9,
    )
    fig.tight_layout()
    # The title and the legend lie outside the room's axes: keep both in the image.
    fig.savefig(path, dpi=visualize.DPI, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    """Write or check the tables; return 0 when they match."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--write", action="store_true", help="write the tables and the figure"
    )
    mode.add_argument("--check", action="store_true", help="regenerate and compare")
    parser.add_argument(
        "--runs", type=Path, default=RUNS, help="the nine runs' directory"
    )
    parser.add_argument(
        "--settings",
        type=Path,
        default=vf.SETTINGS_PATH,
        help="the renderer's settings",
    )
    args = parser.parse_args(argv)
    study = Study(args.runs, args.settings)
    text, contradictions = build(study)
    for line in contradictions:
        print("PATH CONTRADICTION:", line)
    if args.write:
        TABLES.write_text(text, encoding="utf-8", newline="\n")
        draw(study, FIGURE)
        print(f"wrote {TABLES} and {FIGURE}")
        return 0
    held = TABLES.read_text(encoding="utf-8").replace("\r\n", "\n")
    if held == text:
        print("check: the tables match the run files")
        return 0
    diff = difflib.unified_diff(
        held.splitlines(),
        text.splitlines(),
        "tables110.md",
        "regenerated",
        lineterm="",
        n=0,
    )
    print("check: the tables differ from the run files")
    for line in list(diff)[:40]:
        print(line)
    return 1


if __name__ == "__main__":
    sys.exit(main())
