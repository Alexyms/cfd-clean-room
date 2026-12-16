#!/usr/bin/env python
"""Convert a room's release batch file into the decision page's data (prompts 113, 114).

Run from the repository root with the project's interpreter, once per room
(REQ-D07, REQ-D08):

    python scripts/page_data.py results/decision/release_records.h5 \\
        --room purpose_built --config configs/decision/page.yaml \\
        --out site/decision_tools/data

The page (``site/decision_tools/index.html``) loads each room's data as a
script file from its own folder, ``data/room_<name>.js``, since a browser
refuses ``fetch`` from a page opened from a folder (REQ-U04). The file adds
to ``globalThis.DECISION_ROOMS`` a description of the data (``meta``, JSON)
and its arrays (``blob``): one byte string, gzip-compressed and written in
base64, which the page decompresses with the browser's own
``DecompressionStream``. The page's configuration names the rooms, their
order and the batch configuration each room's records were made under.

What the arrays hold is the record's own values, bit for bit: times as the
record's float32, readings, levels and the room's times as float64. Only the
candidate points may be thinned, to a stated spacing along each mounting
surface and, for stands, in both directions (``kept_points``); the configured
sensors are always kept. The first reach times are stored sparsely: for each
spot, the points that reach the ladder's lowest level, each with its peak,
its peak's time and its reach times up to its peak. A point a spot never
reaches at the lowest level holds nothing, which the page reads as never
(+inf), as the record does. "Never" and "above at the run's end" stay their
own values: +inf and -inf in IEEE form, never numbers.

The output is deterministic: the same records and configuration give the same
bytes (the gzip stream carries no time), and its SHA-256 is printed and
written beside it in ``data/records.sha256``.

Exit status: 0 when written, 2 when the records or the configuration are
refused.
"""

import argparse
import base64
import gzip
import hashlib
import json
import math
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import decision_reference as dr  # noqa: E402 -- follows sys.path.insert
from src import release_batch as rb  # noqa: E402 -- follows sys.path.insert
from src.config import (  # noqa: E402 -- follows sys.path.insert
    MOUNT_CEILING,
    MOUNT_OBSTACLE_SIDES,
    MOUNT_OBSTACLE_TOPS,
    MOUNT_STAND,
    MOUNT_WALLS,
    SimConfig,
)
from src.mesh import Mesh  # noqa: E402 -- follows sys.path.insert
from src.placement import candidates  # noqa: E402 -- follows sys.path.insert

FORMAT = "decision_page/1"
EXIT_DONE = 0
EXIT_REFUSED = 2
# A room's data file and its hash, by the room's name.
DATA_FILE = "room_{name}.js"
HASH_FILE = "room_{name}.sha256"
ISO_CLASSES = range(1, 10)
# Each surface's bit in ``point_surface``, and the direction its points are
# thinned along: the cell index (j for a row, i for a column) that must sit on
# the spacing's lattice. A stand's point is thinned in both.
SURFACES: dict[str, tuple[int, tuple[str, ...]]] = {
    MOUNT_WALLS: (1, ("j",)),
    MOUNT_CEILING: (2, ("i",)),
    MOUNT_OBSTACLE_TOPS: (4, ("i",)),
    MOUNT_OBSTACLE_SIDES: (8, ("j",)),
    MOUNT_STAND: (16, ("j", "i")),
}
CONFIGURED_BIT = 32
# The record's datasets the page reads, and their dtypes in the blob.
ALIGN = 8


class PageDataError(ValueError):
    """The records or the page's configuration are refused."""


@dataclass(frozen=True)
class RoomSpec:
    """One room of the page (``page.rooms``).

    Parameters
    ----------
    name : str
        Its data file's name, ``room_<name>.js``.
    title : str
        The room in the page's words.
    batch : Path
        The batch configuration its records were made under.
    flow : str
        What runs in its normal operation, as the page says it.
    decided : str
        Who set its batch's cap, and when.
    """

    name: str
    title: str
    batch: Path
    flow: str
    decided: str


@dataclass(frozen=True)
class PageSpec:
    """The page's configuration (``configs/decision/page.yaml``).

    Parameters
    ----------
    path : Path
    rooms : tuple[RoomSpec, ...]
        In the page's order.
    spacing : float or None
        Metres between kept candidates; None keeps every candidate.
    above_obstacles : float
        The height of the region over each obstacle's top, metres.
    floor_air : float
        The height of the region along the floor, metres.
    default_weight : float
        Each region's weight before the reader changes it.
    max_count : int
        The most sensors the page's best layout may be asked for.
    lowest_stand : float
        Metres: a point only a stand can hold is left out below it.
    compare_counts : int
        The comparison's largest sensor count.
    compare_within : tuple[float, ...]
        The comparison's times, seconds from the release's start.
    """

    path: Path
    rooms: tuple[RoomSpec, ...]
    spacing: float | None
    above_obstacles: float
    floor_air: float
    default_weight: float
    max_count: int
    lowest_stand: float
    compare_counts: int
    compare_within: tuple[float, ...]

    def room(self, name: str) -> RoomSpec:
        """The room of this name, or refused."""
        for room in self.rooms:
            if room.name == name:
                return room
        raise PageDataError(
            f"{self.path}: no room {name!r}; rooms: {[r.name for r in self.rooms]}"
        )


def _positive(value: object, where: str) -> float:
    """A positive finite real number, or refused."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise PageDataError(f"{where} must be a number, got {value!r}")
    number = float(value)
    if not (math.isfinite(number) and number > 0.0):
        raise PageDataError(f"{where} must be positive and finite, got {number}")
    return number


def load_page_spec(path: str | Path) -> PageSpec:
    """Read and check the page's configuration."""
    path = Path(path)
    document = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(document, dict) or not isinstance(document.get("page"), dict):
        raise PageDataError(f"{path}: no 'page' section")
    page = document["page"]
    for key in ("rooms", "spacing", "regions", "max_count", "comparison"):
        if key not in page:
            raise PageDataError(f"{path}: page.{key} is missing")
    regions = page["regions"]
    if not isinstance(regions, dict):
        raise PageDataError(f"{path}: page.regions must be a mapping")
    for key in ("above_obstacles", "floor_air", "default_weight"):
        if key not in regions:
            raise PageDataError(f"{path}: page.regions.{key} is missing")
    rooms = page["rooms"]
    if not isinstance(rooms, list) or not rooms:
        raise PageDataError(f"{path}: page.rooms must be a non-empty list")
    specs = []
    for n, room in enumerate(rooms):
        where = f"page.rooms[{n}]"
        if not isinstance(room, dict):
            raise PageDataError(f"{path}: {where} must be a mapping")
        for key in ("name", "title", "batch", "flow", "decided"):
            if not isinstance(room.get(key), str) or not room[key]:
                raise PageDataError(f"{path}: {where}.{key} must be a non-empty string")
        if not room["name"].replace("_", "").isalnum():
            raise PageDataError(f"{path}: {where}.name must be letters, digits and _")
        specs.append(
            RoomSpec(
                name=room["name"],
                title=room["title"],
                batch=(path.parent / room["batch"]).resolve(),
                flow=room["flow"],
                decided=room["decided"],
            )
        )
    if len({r.name for r in specs}) != len(specs):
        raise PageDataError(f"{path}: two rooms share a name")
    comparison = page["comparison"]
    if not isinstance(comparison, dict):
        raise PageDataError(f"{path}: page.comparison must be a mapping")
    counts = comparison.get("counts")
    if isinstance(counts, bool) or not isinstance(counts, int) or counts < 1:
        raise PageDataError(f"{path}: page.comparison.counts must be a positive int")
    within = comparison.get("within")
    if not isinstance(within, list) or not within:
        raise PageDataError(f"{path}: page.comparison.within must be a list of seconds")
    within = tuple(
        _positive(t, f"page.comparison.within[{n}]") for n, t in enumerate(within)
    )
    spacing = page["spacing"]
    max_count = page["max_count"]
    if isinstance(max_count, bool) or not isinstance(max_count, int) or max_count < 1:
        raise PageDataError(f"{path}: page.max_count must be a positive int")
    return PageSpec(
        path=path,
        rooms=tuple(specs),
        spacing=None if spacing is None else _positive(spacing, "page.spacing"),
        above_obstacles=_positive(
            regions["above_obstacles"], "page.regions.above_obstacles"
        ),
        floor_air=_positive(regions["floor_air"], "page.regions.floor_air"),
        default_weight=_positive(
            regions["default_weight"], "page.regions.default_weight"
        ),
        max_count=max_count,
        lowest_stand=dr.lowest_stand(path),
        compare_counts=counts,
        compare_within=within,
    )


def file_sha256(path: Path) -> str:
    """SHA-256 of a file's bytes as they are."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def surface_bits(config: SimConfig, mesh: Mesh, cells: np.ndarray) -> np.ndarray:
    """Each point's mounting surfaces, as the bits of ``SURFACES``.

    Each surface's candidates are ``placement.candidates`` over that surface
    alone, with the placement section's standoff and stand heights; a point
    near two surfaces carries both bits.
    """
    placement = config.placement
    assert placement is not None
    index = {(int(j), int(i)): n for n, (j, i) in enumerate(cells)}
    bits = np.zeros(len(cells), dtype=np.uint8)
    for name in placement.mount:
        if name not in SURFACES:
            continue
        found = candidates(
            mesh,
            config,
            [name],
            placement.standoff,
            stand_height=placement.stand_height,
        )
        for j, i in found:
            n = index.get((int(j), int(i)))
            if n is not None:
                bits[n] |= SURFACES[name][0]
    return bits


def kept_points(
    cells: np.ndarray,
    configured: np.ndarray,
    bits: np.ndarray,
    spacing: float | None,
    cell_size: tuple[float, float],
) -> np.ndarray:
    """The point indices the page keeps, ascending.

    Every configured sensor is kept. A candidate is kept when, on some surface
    it belongs to, each of the cell indices that surface is thinned along is a
    whole multiple of ``spacing`` over the cell's size; with ``spacing`` None
    every candidate is kept.

    Parameters
    ----------
    cells : np.ndarray
        [points, 2] int64, (j, i).
    configured : np.ndarray
        [points] bool.
    bits : np.ndarray
        [points] uint8, ``surface_bits``.
    spacing : float or None
        Metres.
    cell_size : tuple[float, float]
        (dx, dy), metres: the grid is uniform.
    """
    if spacing is None:
        return np.arange(len(cells), dtype=np.int64)
    dx, dy = cell_size
    step = {"i": round(spacing / dx), "j": round(spacing / dy)}
    for axis, size in (("i", dx), ("j", dy)):
        if step[axis] < 1 or not math.isclose(step[axis] * size, spacing, rel_tol=1e-9):
            raise PageDataError(
                f"spacing {spacing} m is not a whole number of cells of {size} m"
            )
    keep = configured.copy()
    for bit, axes in SURFACES.values():
        on = (bits & bit) != 0
        for axis in axes:
            column = cells[:, 1] if axis == "i" else cells[:, 0]
            on &= column % step[axis] == 0
        keep |= on
    return np.nonzero(keep)[0].astype(np.int64)


def regions(config: SimConfig, spec: PageSpec) -> list[dict]:
    """The weightable regions: one over each obstacle's top, then the floor's air."""
    found = []
    for obstacle in config.obstacles:
        found.append(
            {
                "name": f"{obstacle.name.replace('_', ' ')} top",
                "box": [
                    obstacle.x_start,
                    obstacle.x_end,
                    obstacle.y_end,
                    obstacle.y_end + spec.above_obstacles,
                ],
                "weight": spec.default_weight,
            }
        )
    found.append(
        {
            "name": "floor-level air",
            "box": [0.0, config.room_width, 0.0, spec.floor_air],
            "weight": spec.default_weight,
        }
    )
    return found


def geometry(config: SimConfig) -> dict:
    """What the page draws: the room, its obstacles, openings, door and sensors."""
    openings = []
    for name, segment in config.boundaries.items():
        if segment.location is None:
            continue
        if segment.location in ("top", "bottom"):
            span = [segment.x_start, segment.x_end]
        else:
            span = [segment.y_start, segment.y_end]
        openings.append(
            {
                "name": name,
                "type": segment.type,
                "edge": segment.location,
                "span": span,
            }
        )
    return {
        "width": config.room_width,
        "height": config.room_height,
        "grid": [config.nx, config.ny],
        "obstacles": [
            {
                "name": o.name,
                "box": [o.x_start, o.x_end, o.y_start, o.y_end],
            }
            for o in config.obstacles
        ],
        "boundaries": openings,
        "sensors": [{"name": s.name, "x": s.x, "y": s.y} for s in config.sensors],
    }


def _attribute(value: object) -> object:
    """An HDF5 attribute as JSON."""
    if isinstance(value, bytes):
        return value.decode("utf-8")
    if isinstance(value, np.ndarray):
        return [_attribute(v) for v in value.tolist()]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


def _sections(arrays: Sequence[tuple[str, np.ndarray]]) -> tuple[bytes, list[dict]]:
    """The arrays laid end to end, each at a multiple of eight bytes, and their table."""
    parts: list[bytes] = []
    table: list[dict] = []
    offset = 0
    for name, array in arrays:
        data = np.ascontiguousarray(array)
        raw = data.astype(data.dtype.newbyteorder("<"), copy=False).tobytes()
        table.append(
            {
                "name": name,
                "dtype": data.dtype.name,
                "offset": offset,
                "length": int(data.size),
            }
        )
        pad = (-len(raw)) % ALIGN
        parts.append(raw + b"\0" * pad)
        offset += len(raw) + pad
    return b"".join(parts), table


def iso_class(config: SimConfig, diameter: float, limit: float) -> int:
    """The ISO 14644-1 class whose limit at ``diameter`` is ``limit``.

    The class the configuration states (``thresholds.iso_class``), or the one
    whose formula, C = 10^N (0.1 um / D)^2.08 rounded to three significant
    figures, gives the configured limit.

    Raises
    ------
    PageDataError
        If no class from 1 to 9 gives it.
    """
    for n in ISO_CLASSES:
        value = 10.0**n * (0.1e-6 / diameter) ** 2.08
        rounded = round(value, 2 - math.floor(math.log10(value)))
        if math.isclose(rounded, limit, rel_tol=1e-12):
            return n
    raise PageDataError(f"the class limit {limit} is no ISO 14644-1 class's")


def build(records_path: Path, spec: PageSpec, room: str) -> tuple[dict, bytes]:
    """A room's description and its arrays, from its batch file.

    Raises
    ------
    PageDataError
        If the records were not made under the configuration's batch, base and
        scenario (their SHA-256 differ from the records' attributes), or a
        point reaches a level above its peak.
    """
    chosen = spec.room(room)
    batch = rb.load_spec(chosen.batch)
    config = rb.room_config(batch)
    mesh = Mesh(config)
    with h5py.File(records_path, "r") as handle:
        attrs = {key: _attribute(handle.attrs[key]) for key in sorted(handle.attrs)}
        expected = {
            "batch_sha256": batch.sha256,
            "base_sha256": rb.file_sha256(batch.base),
            "scenario_sha256": rb.file_sha256(batch.scenario),
        }
        for key, value in expected.items():
            if attrs.get(key) != value:
                raise PageDataError(
                    f"the records' {key} is {attrs.get(key)}, the configuration's "
                    f"{value}: the records were not made under {chosen.batch}"
                )
        cells = handle["point_cell"][()]
        configured = handle["point_configured"][()].astype(bool)
        bits = surface_bits(config, mesh, cells)
        bits[configured] |= CONFIGURED_BIT
        dx = float(mesh.x[1] - mesh.x[0])
        dy = float(mesh.y[1] - mesh.y[0])
        keep = kept_points(cells, configured, bits, spec.spacing, (dx, dy))
        # Prompt 114: a point only a stand can hold is no candidate below the
        # lowest stand; the records keep it.
        centres = handle["point_centre"][()]
        low = (
            rb.stand_only(config, mesh, cells)
            & (centres[:, 1] < spec.lowest_stand)
            & ~configured
        )
        keep = keep[~low[keep]]
        levels = handle["levels"][()].astype(np.float64)
        spots = handle["spot_name"].shape[0]
        pair_start = np.zeros(spots + 1, dtype=np.uint32)
        pair_point: list[np.ndarray] = []
        pair_count: list[np.ndarray] = []
        pair_peak: list[np.ndarray] = []
        pair_peak_time: list[np.ndarray] = []
        times: list[np.ndarray] = []
        for s in range(spots):
            first = handle["first_reach"][s][keep]  # [kept, levels] float32
            peak = handle["peak"][s][keep]
            peak_time = handle["peak_time"][s][keep]
            reached = np.isfinite(first)
            count = reached.sum(axis=1)
            if not np.array_equal(reached, np.arange(levels.size) < count[:, None]):
                raise PageDataError(
                    f"spot {s}: a point's reached levels are not a prefix"
                )
            if not np.array_equal(reached, levels[None, :] <= peak[:, None]):
                raise PageDataError(
                    f"spot {s}: a level is reached above a point's peak"
                )
            some = np.nonzero(count > 0)[0]
            pair_start[s + 1] = pair_start[s] + some.size
            pair_point.append(some.astype(np.uint16))
            pair_count.append(count[some].astype(np.uint8))
            pair_peak.append(peak[some].astype(np.float64))
            pair_peak_time.append(peak_time[some].astype(np.float32))
            times.append(first[some][reached[some]].astype(np.float32))
        spot_names = [_attribute(n) for n in handle["spot_name"][()]]
        point_names = [_attribute(n) for n in handle["point_name"][()][keep]]
        arrays = [
            ("levels", levels),
            ("spot_centre", handle["spot_centre"][()].astype(np.float64)),
            ("spot_box", handle["spot_box"][()].astype(np.float64)),
            ("spot_run_end", handle["spot_run_end"][()].astype(np.float64)),
            ("room_last_above", handle["room_last_above"][()].astype(np.float64)),
            ("room_peak", handle["room_peak"][()].astype(np.float64)),
            ("room_peak_time", handle["room_peak_time"][()].astype(np.float64)),
            ("point_centre", handle["point_centre"][()][keep].astype(np.float64)),
            ("pair_peak", np.concatenate(pair_peak)),
            ("point_cell", cells[keep].astype(np.int32)),
            ("pair_start", pair_start),
            ("pair_peak_time", np.concatenate(pair_peak_time)),
            ("times", np.concatenate(times)),
            ("pair_point", np.concatenate(pair_point)),
            ("spot_capped", handle["spot_capped"][()].astype(np.uint8)),
            ("spot_extra", handle["spot_extra"][()].astype(np.uint8)),
            ("point_configured", configured[keep].astype(np.uint8)),
            ("point_surface", bits[keep]),
            ("point_record_index", keep.astype(np.uint16)),
            ("pair_count", np.concatenate(pair_count)),
        ]
    if len(keep) > np.iinfo(np.uint16).max:
        raise PageDataError("more points than a uint16 index holds")
    blob, table = _sections(arrays)
    meta = {
        "format": FORMAT,
        "source": {
            "file": records_path.name,
            "sha256": file_sha256(records_path),
            "attributes": attrs,
        },
        "thinning": {
            "spacing": spec.spacing,
            "kept": len(keep),
            "points": len(cells),
            "candidates_kept": int((~configured[keep]).sum()),
            "candidates": int((~configured).sum()),
            "lowest_stand": spec.lowest_stand,
            "low_stands": int(low.sum()),
        },
        "counts": {
            "spots": int(spots),
            "points": len(keep),
            "levels": int(levels.size),
            "pairs": int(pair_start[-1]),
            "times": int(sum(t.size for t in times)),
        },
        "spots": {"names": spot_names},
        "points": {"names": point_names},
        "surfaces": {name: bit for name, (bit, _) in SURFACES.items()}
        | {"configured": CONFIGURED_BIT},
        "regions": regions(config, spec),
        "page": {
            "max_count": spec.max_count,
            "compare_counts": spec.compare_counts,
            "compare_within": list(spec.compare_within),
        },
        "room": geometry(config)
        | {
            "name": chosen.name,
            "title": chosen.title,
            "flow": chosen.flow,
            "decided": chosen.decided,
            "base": f"configs/{batch.base.name}",
            "batch": f"configs/decision/{batch.path.name}",
            "iso_class": iso_class(
                config, float(attrs["channel_diameter"]), float(attrs["class_limit"])
            ),
            "placement_count": config.placement.count,
        },
        "release": {
            "unit": (
                "the equipment dust scenario's release: "
                f"{attrs['release_emission'][0]:g} particles per second per metre of "
                f"depth in each of the {len(attrs['release_emission'])} sizes for "
                f"{attrs['release_duration']:g} s"
            ),
        },
        "sections": table,
    }
    return meta, blob


def render(meta: dict, blob: bytes) -> bytes:
    """``data/room_<name>.js``: the description and the gzip-compressed arrays in base64."""
    packed = gzip.compress(blob, compresslevel=9, mtime=0)
    text = (
        "// GENERATED by scripts/page_data.py from a room's release batch file. "
        "Do not edit by hand.\n"
        "(globalThis.DECISION_ROOMS = globalThis.DECISION_ROOMS || []).push({\n"
        f'"meta": {json.dumps(meta, sort_keys=True, allow_nan=False)},\n'
        f'"blob": "{base64.b64encode(packed).decode("ascii")}"\n'
        "});\n"
    )
    return text.encode("utf-8")


def data_file(name: str) -> str:
    """A room's data file's name."""
    return DATA_FILE.format(name=name)


def hash_file(name: str) -> str:
    """A room's data file's hash file's name."""
    return HASH_FILE.format(name=name)


def write(out: Path, content: bytes, name: str) -> str:
    """Write room ``name``'s data file and its SHA-256 into ``out``; the SHA-256."""
    out.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(content).hexdigest()
    (out / data_file(name)).write_bytes(content)
    (out / hash_file(name)).write_text(
        f"{digest}  {data_file(name)}\n", encoding="utf-8", newline="\n"
    )
    return digest


def read(path: Path) -> tuple[dict, dict[str, np.ndarray]]:
    """Read a room's data file back: its description and its arrays by name."""
    text = path.read_text(encoding="utf-8")
    start = text.index('"meta": ') + len('"meta": ')
    end = text.index(',\n"blob": "')
    meta = json.loads(text[start:end])
    encoded = text[end + len(',\n"blob": "') : text.rindex('"\n});')]
    blob = gzip.decompress(base64.b64decode(encoded))
    arrays = {}
    for section in meta["sections"]:
        dtype = np.dtype(section["dtype"]).newbyteorder("<")
        arrays[section["name"]] = np.frombuffer(
            blob, dtype=dtype, count=section["length"], offset=section["offset"]
        )
    return meta, arrays


def main(argv: list[str] | None = None) -> int:
    """Convert the records; the exit status."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("records", type=Path, help="the room's release batch file")
    parser.add_argument(
        "--room", required=True, help="the room's name in the page's configuration"
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "configs" / "decision" / "page.yaml",
        help="the page's configuration",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "site" / "decision_tools" / "data",
        help="the page's data folder",
    )
    args = parser.parse_args(argv)
    try:
        spec = load_page_spec(args.config)
        meta, blob = build(args.records, spec, args.room)
    except (PageDataError, OSError, KeyError) as error:
        print(f"page_data: {error}", file=sys.stderr)
        return EXIT_REFUSED
    content = render(meta, blob)
    digest = write(args.out, content, args.room)
    print(
        f"Wrote {args.out / data_file(args.room)}: {len(content) / 1e6:.2f} MB, "
        f"{meta['thinning']['candidates_kept']} of {meta['thinning']['candidates']} "
        f"candidates, sha256 {digest}"
    )
    return EXIT_DONE


if __name__ == "__main__":
    raise SystemExit(main())
