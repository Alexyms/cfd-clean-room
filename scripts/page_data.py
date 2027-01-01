#!/usr/bin/env python
"""Convert the release batch's file into the decision page's data (prompt 113; REQ-D07).

Run from the repository root with the project's interpreter:

    python scripts/page_data.py results/decision/release_records_122.h5 \\
        --config configs/decision/page.yaml --out site/decision_tools/data

The page (``site/decision_tools/index.html``) loads its data as a script file
from its own folder, ``data/records.js``, since a browser refuses ``fetch``
from a page opened from a folder (REQ-U04). The file sets
``globalThis.DECISION_DATA`` to a description of the data (``meta``, JSON)
and its arrays (``blob``): one byte string, gzip-compressed and written in
base64, which the page decompresses with the browser's own
``DecompressionStream``.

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
from collections.abc import Mapping, Sequence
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
DATA_FILE = "records.js"
HASH_FILE = "records.sha256"
# The shares chosen layouts detect of releases kept out of their choice, measured
# once on the product's records (scripts/site_figures.py).
HELD_OUT = ROOT / "docs" / "reports" / "probe123" / "site_figures.json"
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
class PageSpec:
    """The page's configuration (``configs/decision/page.yaml``).

    Parameters
    ----------
    path : Path
    batch : Path
        The batch configuration the records were made under.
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
    window : float
        Backtracking's default observation window, seconds after the first
        detection (prompt 120).
    rules : CandidateRules
        The rules that leave points out of the candidates (prompt 120,
        AUD-09).
    back_link : str
        The address of the page's link back to the project's page.
    labels : dict[str, str]
        What a reader sees for each piece of equipment, by its configured
        name: the renderer's own labels (prompt 124).
    """

    path: Path
    batch: Path
    spacing: float | None
    above_obstacles: float
    floor_air: float
    default_weight: float
    max_count: int
    window: float
    rules: dr.CandidateRules
    back_link: str
    labels: dict[str, str]


def equipment_labels(path: Path) -> dict[str, str]:
    """The ``labels`` section of the renderer's settings: words by configured name.

    Raises
    ------
    PageDataError
        If the file or its section is missing, or a label is not a
        non-empty text.
    """
    if not path.is_file():
        raise PageDataError(f"page.labels names no file: {path}")
    document = yaml.safe_load(path.read_text(encoding="utf-8"))
    section = document.get("labels") if isinstance(document, dict) else None
    if not isinstance(section, dict):
        raise PageDataError(f"{path}: no 'labels' section")
    for name, label in section.items():
        if not isinstance(label, str) or not label.strip():
            raise PageDataError(f"{path}: labels.{name} must be a text")
    return {str(name): label for name, label in section.items()}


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
    for key in (
        "batch",
        "labels",
        "spacing",
        "regions",
        "max_count",
        "window",
        "back_link",
    ):
        if key not in page:
            raise PageDataError(f"{path}: page.{key} is missing")
    regions = page["regions"]
    if not isinstance(regions, dict):
        raise PageDataError(f"{path}: page.regions must be a mapping")
    for key in ("above_obstacles", "floor_air", "default_weight"):
        if key not in regions:
            raise PageDataError(f"{path}: page.regions.{key} is missing")
    spacing = page["spacing"]
    max_count = page["max_count"]
    if isinstance(max_count, bool) or not isinstance(max_count, int) or max_count < 1:
        raise PageDataError(f"{path}: page.max_count must be a positive int")
    back_link = page["back_link"]
    if not isinstance(back_link, str) or not back_link.endswith(".html"):
        raise PageDataError(
            f"{path}: page.back_link must be the address of an .html page, "
            f"got {back_link!r}"
        )
    return PageSpec(
        path=path,
        batch=(path.parent / str(page["batch"])).resolve(),
        spacing=None if spacing is None else _positive(spacing, "page.spacing"),
        above_obstacles=_positive(
            regions["above_obstacles"], "page.regions.above_obstacles"
        ),
        floor_air=_positive(regions["floor_air"], "page.regions.floor_air"),
        default_weight=_positive(
            regions["default_weight"], "page.regions.default_weight"
        ),
        max_count=max_count,
        window=_positive(page["window"], "page.window"),
        rules=dr.candidate_rules(path),
        back_link=back_link,
        labels=equipment_labels((path.parent / str(page["labels"])).resolve()),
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
                "name": f"{spec.labels[obstacle.name]} top",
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


def air_changes(config: SimConfig) -> float:
    """The room's air changes an hour: its supply's flow over its volume, per metre of depth.

    The supply is every velocity inlet, its speed normal to its edge times its
    span; the volume is the room's width times its height (prompt 122,
    AUD-13: the scope block names the one room the records are of). An inlet
    that returns what an outlet drew (``recirculate_from``) brings in no air.
    """
    supplied = 0.0
    for segment in config.boundaries.values():
        if segment.type != "velocity_inlet" or segment.location is None:
            continue
        if segment.recirculate_from is not None:
            continue
        if segment.location in ("top", "bottom"):
            span = segment.x_end - segment.x_start
            normal = segment.v_velocity
        else:
            span = segment.y_end - segment.y_start
            normal = segment.u_velocity
        speed = abs(segment.velocity if normal is None else normal)
        supplied += speed * span
    return 3600.0 * supplied / (config.room_width * config.room_height)


def geometry(config: SimConfig, labels: Mapping[str, str]) -> dict:
    """What the page draws: the room, its obstacles, openings, door and sensors.

    ``labels`` gives each obstacle the words the page shows for it.
    """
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
                "label": labels[o.name],
                "box": [o.x_start, o.x_end, o.y_start, o.y_end],
            }
            for o in config.obstacles
        ],
        "boundaries": openings,
        "sensors": [{"name": s.name, "x": s.x, "y": s.y} for s in config.sensors],
        "air_changes_per_hour": air_changes(config),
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


def held_out_shares(path: Path, records_sha256: str, spec: PageSpec) -> dict | None:
    """The shares measured on releases kept out of the choice (REQ-U05), or None.

    They belong to one records file, with every candidate kept: for any other
    the page has no such share and says so by its label.

    Parameters
    ----------
    path : Path
        ``scripts/site_figures.py``'s numbers.
    records_sha256 : str
        The records file the page is built from.
    spec : PageSpec

    Returns
    -------
    dict or None
        ``floor`` and ``size``, the settings they were measured at, and
        ``shares``, one ``sensors`` and ``share`` a count.
    """
    if spec.spacing is not None or not path.is_file():
        return None
    read = json.loads(path.read_text(encoding="utf-8"))
    if read["source"]["records_sha256"] != records_sha256:
        return None
    return {
        "floor": read["noise_floor_per_m3"],
        "size": read["release_units"],
        "shares": [
            {"sensors": row["sensors"], "share": row["mean"]}
            for row in read["held_out"]
        ],
    }


def build(
    records_path: Path,
    spec: PageSpec,
    *,
    require_flow: bool = True,
    held_out: Path = HELD_OUT,
) -> tuple[dict, bytes]:
    """The page's description and its arrays, from the batch file.

    Parameters
    ----------
    records_path : Path
        The batch file.
    spec : PageSpec
        The page's configuration.
    require_flow : bool
        Refuse records that do not show their flow state converged
        (``release_batch.check_flow_provenance``). The command always requires it; only a test of the
        page's arithmetic on records made before prompt 120 passes False.
    held_out : Path
        Where the shares on releases kept out of the choice are read
        (``held_out_shares``).

    Raises
    ------
    PageDataError
        If the records were not made under the configuration's batch, base and
        scenario (their SHA-256 differ from the records' attributes), their
        flow state is not shown converged, a piece of equipment has no
        label, or a point reaches a level above its peak.
    """
    batch = rb.load_spec(spec.batch)
    config = rb.room_config(batch)
    unlabelled = [o.name for o in config.obstacles if o.name not in spec.labels]
    if unlabelled:
        raise PageDataError(f"page.labels gives {', '.join(unlabelled)} no words")
    mesh = Mesh(config)
    with h5py.File(records_path, "r") as handle:
        attrs = {key: _attribute(handle.attrs[key]) for key in sorted(handle.attrs)}
        if require_flow:
            try:
                rb.check_flow_provenance(attrs, config)
            except ValueError as error:
                raise PageDataError(str(error)) from error
        expected = {
            "batch_sha256": batch.sha256,
            "base_sha256": rb.file_sha256(batch.base),
            "scenario_sha256": rb.file_sha256(batch.scenario),
        }
        for key, value in expected.items():
            if attrs.get(key) != value:
                raise PageDataError(
                    f"the records' {key} is {attrs.get(key)}, the configuration's "
                    f"{value}: the records were not made under {spec.batch}"
                )
        cells = handle["point_cell"][()]
        configured = handle["point_configured"][()].astype(bool)
        bits = surface_bits(config, mesh, cells)
        bits[configured] |= CONFIGURED_BIT
        dx = float(mesh.x[1] - mesh.x[0])
        dy = float(mesh.y[1] - mesh.y[0])
        keep = kept_points(cells, configured, bits, spec.spacing, (dx, dy))
        # Prompts 114 and 120: the points a candidate rule leaves out are no
        # candidates; the records keep them.
        centres = handle["point_centre"][()]
        rules = dr.left_out(
            centres,
            configured,
            rb.candidate_exclusions(
                config,
                mesh,
                cells,
                spec.rules.door_segments,
                spec.rules.narrowest,
                spec.rules.door_clearance,
            ),
            spec.rules.lowest,
        )
        out = np.zeros(len(cells), dtype=bool)
        for mask in rules.values():
            out |= mask
        keep = keep[~out[keep]]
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
            (
                "spot_frame_interval",
                handle["spot_frame_interval"][()].astype(np.float64),
            ),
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
        # Each spot's clean time at the recorded sizes (prompt 121); records
        # made before hold none, and the page then reads the ladder.
        if "clean_sizes" in handle:
            arrays += [
                ("clean_sizes", handle["clean_sizes"][()].astype(np.float64)),
                (
                    "room_clean_since",
                    handle["room_clean_since"][()].astype(np.float64),
                ),
            ]
    if len(keep) > np.iinfo(np.uint16).max:
        raise PageDataError("more points than a uint16 index holds")
    blob, table = _sections(arrays)
    sha256 = file_sha256(records_path)
    meta = {
        "format": FORMAT,
        "held_out": held_out_shares(held_out, sha256, spec),
        "source": {
            "file": records_path.name,
            "sha256": sha256,
            "attributes": attrs,
        },
        "thinning": {
            "spacing": spec.spacing,
            "kept": len(keep),
            "points": len(cells),
            "candidates_kept": int((~configured[keep]).sum()),
            "candidates": int((~configured).sum()),
            "left_out": int(out.sum()),
            "rules": [
                {
                    "name": name,
                    "reason": spec.rules.reasons[name],
                    "count": int(mask.sum()),
                }
                for name, mask in rules.items()
            ],
            "lowest": spec.rules.lowest,
            "narrowest": spec.rules.narrowest,
            "door_clearance": spec.rules.door_clearance,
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
            "window": spec.window,
            "back_link": spec.back_link,
        },
        "room": geometry(config, spec.labels),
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
    """``data/records.js``: the description and the gzip-compressed arrays in base64."""
    packed = gzip.compress(blob, compresslevel=9, mtime=0)
    text = (
        "// GENERATED by scripts/page_data.py from the release batch's file. "
        "Do not edit by hand.\n"
        "globalThis.DECISION_DATA = {\n"
        f'"meta": {json.dumps(meta, sort_keys=True, allow_nan=False)},\n'
        f'"blob": "{base64.b64encode(packed).decode("ascii")}"\n'
        "};\n"
    )
    return text.encode("utf-8")


def write(out: Path, content: bytes) -> str:
    """Write ``records.js`` and its SHA-256 into ``out``; the SHA-256."""
    out.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(content).hexdigest()
    (out / DATA_FILE).write_bytes(content)
    (out / HASH_FILE).write_text(
        f"{digest}  {DATA_FILE}\n", encoding="utf-8", newline="\n"
    )
    return digest


def read(path: Path) -> tuple[dict, dict[str, np.ndarray]]:
    """Read a ``records.js`` back: its description and its arrays by name."""
    text = path.read_text(encoding="utf-8")
    start = text.index('"meta": ') + len('"meta": ')
    end = text.index(',\n"blob": "')
    meta = json.loads(text[start:end])
    encoded = text[end + len(',\n"blob": "') : text.rindex('"\n};')]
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
    parser.add_argument("records", type=Path, help="the release batch's file")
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
        meta, blob = build(args.records, spec)
    except (PageDataError, OSError, KeyError) as error:
        print(f"page_data: {error}", file=sys.stderr)
        return EXIT_REFUSED
    content = render(meta, blob)
    digest = write(args.out, content)
    print(
        f"Wrote {args.out / DATA_FILE}: {len(content) / 1e6:.2f} MB, "
        f"{meta['thinning']['candidates_kept']} of {meta['thinning']['candidates']} "
        f"candidates, sha256 {digest}"
    )
    return EXIT_DONE


if __name__ == "__main__":
    raise SystemExit(main())
