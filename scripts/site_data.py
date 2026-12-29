"""Write the website's data files, one a room, from the release records and a run file.

    python scripts/site_data.py                 # writes results/site_data/*.js
    python scripts/site_data.py --only failed   # one room
    python scripts/site_data.py --check         # exit 1 if a file is not current

The site's interactive pages draw a room from one script file that sets one
variable. The fields and their packing are the pages' own contract, so a page
reads these files unchanged:

- ``nx``, ``ny``; ``us``, ``u``, ``v``: the cell-centred velocity, metres per
  second times ``us``, int16; ``nut``: the eddy viscosity, m^2/s times 1e6,
  int16, cut at ``NUT_MOST``. Rows from the floor up, little-endian, base64;
- ``plume``: one dust release's frames, the counter channel over its class
  limit on a logarithmic scale from 0.01 to 1000, 8 bits, tiled in one PNG,
  each frame's top row the ceiling's; ``t`` is each frame's own time from the
  release's start, seconds;
- ``room``: the obstacles and the openings, the machines' vents, and what the
  failed room has lost;
- ``spots``: the release spots; ``clean``: each spot's clean time, seconds
  from the release's start, null where the run does not show the room clean;
- ``pts``: the recorded points; ``reach``: a bit per spot for each point, the
  releases it detects, each point's row filled to a whole byte; ``usable``: a
  character per point, 1 where the candidate rules permit a sensor;
- ``val``: per cell, one more than the spots its point detects, 0 where no
  point is recorded, cut at 255; ``ok``: a bit per cell, 1 where usable;
- ``conf`` and ``best``: the configured sensors and the greedy layout;
  ``tc`` and ``tb``: each one's detection time at each spot, seconds, -1 for
  never;
- ``eddies``: where the page starts streamlines a line from the ceiling does
  not reach (the failed room's alone);
- ``source``: the files and commits the numbers come from.

Every answer is ``src/decision_reference.py``'s at the default noise floor and
a release of one unit, read as ``scripts/site_figures.py`` reads it. No solver
runs. The files go to ``results/``, which git ignores; a report names their
SHA-256.
"""

from __future__ import annotations

import argparse
import base64
import json
import struct
import sys
import zlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import page_data  # noqa: E402 -- follows sys.path.insert
import site_figures  # noqa: E402 -- follows sys.path.insert

from src import decision_reference as dr  # noqa: E402 -- follows sys.path.insert
from src import release_batch as rb  # noqa: E402 -- follows sys.path.insert
from src.config import SimConfig  # noqa: E402 -- follows sys.path.insert
from src.io_manager import RunFile  # noqa: E402 -- follows sys.path.insert
from src.mesh import SOLID, Mesh  # noqa: E402 -- follows sys.path.insert

BATCHES = ROOT / "configs" / "decision"
RECORDS = ROOT / "results" / "decision"
RUNS = ROOT / "results" / "builder124" / "runs"
OUT = ROOT / "results" / "site_data"
BEST = 12  # sensors of the greedy layout: the most a page places
VELOCITY_SCALE = 1.5e4  # int16 steps to 1 m/s: 2.18 m/s at most
NUT_SCALE = 1.0e6  # int16 steps to 1 m^2/s
NUT_MOST = 0.03  # m^2/s: the most the int16 field is let hold
INT16_MOST = 32767
# The plume's grey levels: this many decades from this power of ten.
PLUME_LOWEST, PLUME_DECADES = -2.0, 5.0
PLUME_COLUMNS = 8
# Seconds from the release's start: a frame just before it, one at it, then one
# a second for twice its 30 s.
PLUME_TIMES = (-1.5, 0.0, *(float(t) for t in range(1, 63)))
SMALLEST = 1.0e-9  # a ratio below it is drawn as nothing; keeps the logarithm finite
# The page's words for the openings.
RETURNED, DISCHARGE, EXHAUST = "fan in", "fan out", "exhaust"
FILTERS_OUT, BLOCKED = "filters missing", "blocked"


@dataclass(frozen=True)
class Room:
    """One room's files.

    Parameters
    ----------
    variable : str
        The page's variable.
    file : str
        The data file's name.
    batch, records, run : Path
        The batch configuration, its records, and a run file of the batch's
        flow with one dust release's frames.
    designed : Path or None
        For a room after failures, the batch configuration of the room it was:
        its candidate rules and what it has lost are read against that room.
    eddies : tuple
        Metres, (x, y): seeds of streamlines in air that turns over.
    """

    variable: str
    file: str
    batch: Path
    records: Path
    run: Path
    designed: Path | None = None
    eddies: tuple[tuple[float, float], ...] = ()


ROOMS = {
    "default": Room(
        "CR",
        "cr-data.js",
        site_figures.BATCH,
        site_figures.RECORDS,
        site_figures.RUN,
    ),
    "designed": Room(
        "CRV",
        "crv-data.js",
        BATCHES / "release_batch_vents.yaml",
        RECORDS / "release_records_vents.h5",
        RUNS / "dust_vents.h5",
    ),
    "failed": Room(
        "CRB",
        "crb-data.js",
        BATCHES / "release_batch_vents_failed.yaml",
        RECORDS / "release_records_vents_failed.h5",
        RUNS / "dust_vents_failed.h5",
        designed=BATCHES / "release_batch_vents.yaml",
        # The site's own seeds: the aisles without a return, the air under the
        # missing filters, the eddies over the bench and in the corners.
        eddies=(
            *((2.75, y) for y in (0.35, 0.5, 0.7, 1.1, 1.35)),
            (2.5, 1.6),
            *((4.75, y) for y in (0.4, 0.6, 1.3, 1.55, 1.75)),
            *((4.0, 2.65), (4.2, 2.75), (3.7, 2.8), (5.75, 1.5), (1.3, 1.3)),
            *((1.2, 1.0), (0.25, 2.6), (7.75, 2.6), (7.8, 0.6), (7.8, 0.25)),
            (7.0, 1.1),
        ),
    ),
}


def base64_of(array: np.ndarray) -> str:
    """An array's bytes, base64."""
    return base64.b64encode(array.tobytes()).decode("ascii")


def int16_of(values: np.ndarray, scale: float, what: str) -> str:
    """Values times ``scale``, rounded, as little-endian int16, base64.

    Raises
    ------
    ValueError
        If a value does not fit: a cut value would be drawn as if measured.
    """
    steps = np.round(values * scale)
    if not np.isfinite(steps).all() or np.abs(steps).max() > INT16_MOST:
        raise ValueError(f"{what} does not fit an int16 at {scale:g} steps a unit")
    return base64_of(steps.astype("<i2"))


def png_of(grey: np.ndarray) -> bytes:
    """An 8-bit grey PNG of a [rows, columns] uint8 array, top row first."""

    def chunk(kind: bytes, body: bytes) -> bytes:
        return (
            struct.pack(">I", len(body))
            + kind
            + body
            + struct.pack(">I", zlib.crc32(kind + body))
        )

    rows, columns = grey.shape
    # Filter 0 before each row: the bytes as they are.
    raw = np.concatenate([np.zeros((rows, 1), "u1"), grey.astype("u1")], axis=1)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", columns, rows, 8, 0, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(raw.tobytes(), 9))
        + chunk(b"IEND", b"")
    )


def plume(times: np.ndarray, ratio: np.ndarray) -> dict:
    """The frames of one release, tiled in one image.

    Parameters
    ----------
    times : np.ndarray
        [frames], seconds from the release's start.
    ratio : np.ndarray
        [frames, ny, nx]: the channel over its class limit.

    Returns
    -------
    dict
        ``img``, ``cols``, ``n``, ``t``: at each of ``PLUME_TIMES`` the stored
        frame nearest it, under its own time.
    """
    chosen = [int(np.abs(times - t).argmin()) for t in PLUME_TIMES]
    _, ny, nx = ratio.shape
    level = (
        np.log10(np.maximum(ratio[chosen], SMALLEST)) - PLUME_LOWEST
    ) / PLUME_DECADES
    grey = np.round(np.clip(level, 0.0, 1.0) * 255.0).astype("u1")
    rows = -(-len(chosen) // PLUME_COLUMNS)
    tiled = np.zeros((rows * ny, PLUME_COLUMNS * nx), "u1")
    for n, frame in enumerate(grey):
        r, c = divmod(n, PLUME_COLUMNS)
        tiled[r * ny : (r + 1) * ny, c * nx : (c + 1) * nx] = frame[::-1]
    return {
        "img": f"data:image/png;base64,{base64.b64encode(png_of(tiled)).decode('ascii')}",
        "cols": PLUME_COLUMNS,
        "n": len(chosen),
        "t": [round(float(times[n]), 2) for n in chosen],
    }


def _vents(config: SimConfig) -> list[dict]:
    """The openings on the machines' faces: ends, direction, words and where the words go."""
    boxes = {o.name: o for o in config.obstacles}
    returned = {b.recirculate_from for b in config.boundaries.values()}
    found = []
    for name, b in config.boundaries.items():
        if b.location != "obstacle":
            continue
        box = boxes[b.obstacle]
        if b.face in ("left", "right"):
            x = box.x_start if b.face == "left" else box.x_end
            ends = [x, b.y_start, x, b.y_end]
        else:
            y = box.y_start if b.face == "bottom" else box.y_end
            ends = [b.x_start, y, b.x_end, y]
        inward = b.type == "velocity_inlet"
        text = DISCHARGE if inward else RETURNED if name in returned else EXHAUST
        # The words sit beside the opening's lower end, or under its middle.
        at, align = {
            "left": ([ends[0] - 0.06, ends[1]], "right"),
            "right": ([ends[0] + 0.07, ends[1] - 0.08], "left"),
        }.get(b.face, ([(ends[0] + ends[2]) / 2, ends[1] - 0.12], "center"))
        found.append(
            {
                "p": ends,
                "kind": "in" if inward else "out",
                "t": text,
                "at": [round(v, 3) for v in at],
                "al": align,
            }
        )
    return found


def _spans(config: SimConfig, edge: str, supply: bool) -> list[tuple[float, float]]:
    """The floor's or the ceiling's openings of one direction, metres along x."""
    return [
        (b.x_start, b.x_end)
        for b in config.boundaries.values()
        if b.location == edge
        and b.type != "wall"
        and (b.type == "velocity_inlet") == supply
    ]


def _without(
    span: tuple[float, float], kept: list[tuple[float, float]]
) -> list[tuple[float, float]]:
    """What is left of a span once the kept ones are taken from it."""
    left = [span]
    for low, high in kept:
        left = [
            part
            for a, b in left
            for part in ((a, min(b, low)), (max(a, high), b))
            if part[1] > part[0]
        ]
    return left


def lost(config: SimConfig, designed: SimConfig) -> list[dict]:
    """What a room no longer has of the supply and the floor returns it was designed with."""
    found = []
    for edge, supply, y, text in (
        ("top", True, config.room_height, FILTERS_OUT),
        ("bottom", False, 0.0, BLOCKED),
    ):
        kept = _spans(config, edge, supply)
        for span in _spans(designed, edge, supply):
            found += [{"p": [a, y, b, y], "t": text} for a, b in _without(span, kept)]
    return found


def drawing(config: SimConfig, designed: SimConfig | None) -> dict:
    """What the page draws of a room: the page data's geometry, the vents, the losses."""
    names = {o.name: o.name for o in config.obstacles}
    room = page_data.geometry(config, names)
    return {
        "air_changes_per_hour": page_data.air_changes(config),
        "width": config.room_width,
        "height": config.room_height,
        "obstacles": [{"name": o["name"], "box": o["box"]} for o in room["obstacles"]],
        "boundaries": [
            {"edge": b["edge"], "name": b["name"], "span": b["span"], "type": b["type"]}
            for b in room["boundaries"]
            if b["edge"] != "obstacle"
        ],
        "sensors": [{"name": s.name, "x": s.x, "y": s.y} for s in config.sensors],
        "vents": _vents(config),
        "gone": [] if designed is None else lost(config, designed),
    }


def _times(values: np.ndarray) -> list[float]:
    """Detection times to a tenth of a second, -1 for never."""
    return [round(float(t), 1) if np.isfinite(t) else -1 for t in values]


def layouts(
    records: dr.ReleaseRecords, cells: np.ndarray, shape: tuple[int, int]
) -> dict:
    """The records' fields: spots, points, what each sees, the layouts, the clean times.

    Parameters
    ----------
    records : ReleaseRecords
        With the candidate rules applied.
    cells : np.ndarray
        [points, 2] int, (j, i).
    shape : tuple[int, int]
        The grid, (ny, nx).

    Returns
    -------
    dict
    """
    floor, size = records.default_floor, site_figures.SIZE
    points = np.arange(records.point_configured.shape[0])
    seen = np.isfinite(dr.detection_times(records, points, floor, size)).T
    usable = records.point_usable
    configured = np.nonzero(records.point_configured)[0]
    best = dr.greedy(records, min(BEST, int(usable.sum())), floor, size).sensors
    counted = np.minimum(seen.sum(axis=1) + 1, 255)
    value, allowed = np.zeros(shape, "u1"), np.zeros(shape, "u1")
    for (j, i), count, permitted in zip(cells, counted, usable, strict=True):
        value[j, i] = max(value[j, i], count)
        allowed[j, i] |= permitted
    placed = [[round(float(x), 3), round(float(y), 3)] for x, y in records.point_centre]
    clean = dr.clean_times(records, size)
    return {
        "spots": [
            [round(float(x), 3), round(float(y), 3)] for x, y in records.spot_centre
        ],
        "conf": [placed[p] for p in configured],
        "best": [placed[p] for p in best],
        "tb": [_times(t) for t in dr.detection_times(records, best, floor, size).T],
        "tc": [
            _times(t) for t in dr.detection_times(records, configured, floor, size).T
        ],
        "clean": [round(float(t), 1) if np.isfinite(t) else None for t in clean],
        "val": base64_of(value),
        "ok": base64_of(np.packbits(allowed, axis=None)),
        "reach": base64_of(np.packbits(seen, axis=1)),
        "pts": placed,
        "usable": "".join("1" if u else "0" for u in usable),
    }


def air(u: np.ndarray, v: np.ndarray, nu_t: np.ndarray) -> dict:
    """The flow's fields at the cell centres.

    Parameters
    ----------
    u, v : np.ndarray
        The face velocities, [ny, nx + 1] and [ny + 1, nx], m/s.
    nu_t : np.ndarray
        [ny, nx], m^2/s.
    """
    return {
        "us": VELOCITY_SCALE,
        "u": int16_of(0.5 * (u[:, 1:] + u[:, :-1]), VELOCITY_SCALE, "u"),
        "v": int16_of(0.5 * (v[1:] + v[:-1]), VELOCITY_SCALE, "v"),
        "nut": int16_of(np.minimum(nu_t, NUT_MOST), NUT_SCALE, "nut"),
    }


def build(room: Room) -> str:
    """One room's data file.

    Raises
    ------
    KeyError
        If the run file does not hold the flow the batch was released in.
    ValueError
        If the records were not made under the room's batch configuration.
    """
    read = site_figures.room_records(room.records, room.batch, room.designed)
    config, attrs = read.config, read.attrs
    fingerprint = str(attrs["flow_fingerprint"])
    run = RunFile(room.run)
    state = run.read_flow_state(fingerprint).state
    solid = Mesh(config).cell_type == SOLID
    frames = run.read_frames()
    channel = sum(frames.fields[int(k)] for k in attrs["channel_classes"])
    ratio = np.where(solid, 0.0, channel) / float(attrs["class_limit"])
    designed = (
        None if room.designed is None else rb.room_config(rb.load_spec(room.designed))
    )
    ny, nx = solid.shape
    data = {
        "nx": nx,
        "ny": ny,
        **air(state.u, state.v, state.nu_t),
        "plume": plume(frames.times - float(attrs["release_onset"]), ratio),
        "room": drawing(config, designed),
        **layouts(read.records, read.cells, (ny, nx)),
        "source": {
            "records": room.records.name,
            "records_sha256": page_data.file_sha256(room.records),
            "records_commit": str(attrs["commit"]),
            "flow_fingerprint": fingerprint,
            "run": room.run.name,
            "run_commit": run.read_config().commit,
        },
    }
    if room.eddies:
        data["eddies"] = [list(p) for p in room.eddies]
    return f"window.{room.variable}={json.dumps(data, separators=(',', ':'))};"


def main(argv: list[str] | None = None) -> int:
    """The command line: write the rooms' files, or check them; the exit status."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--only", nargs="+", choices=sorted(ROOMS), default=None)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    stale = False
    for name in args.only or ROOMS:
        room = ROOMS[name]
        path = args.out / room.file
        content = build(room).encode("ascii")
        if args.check:
            current = path.is_file() and path.read_bytes() == content
            stale |= not current
            print(f"{path} is {'current' if current else 'not what the records give'}")
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
        print(f"{path}: {len(content)} bytes, sha256 {page_data.file_sha256(path)}")
    return int(stale)


if __name__ == "__main__":
    raise SystemExit(main())
