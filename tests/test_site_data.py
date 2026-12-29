"""Tests of the website's data files (prompt 124, section 5): ``scripts/site_data.py``.

Every packed field is unpacked here, by this file's own reading of the pages'
contract, and compared with what it was made from: on small records and
fields whose values are set by hand, in CI, and on each room's records and run
file where they are at hand. A single bit turned in the packed visibility must
be found by the same comparison.
"""

from __future__ import annotations

import base64
import io
import json
import struct
import sys
import zlib
from pathlib import Path

import h5py
import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import site_data as sd  # noqa: E402 -- scripts/ is not a package; path set above
import site_figures as sf  # noqa: E402 -- as site_data

from src import decision_reference as dr  # noqa: E402 -- follows the scripts path
from src.config import SimConfig  # noqa: E402 -- follows the scripts path
from src.io_manager import RunFile  # noqa: E402 -- follows the scripts path

CONFIGS = ROOT / "configs"
LEVELS = np.geomspace(1.0, 1000.0, 13)
FLOOR = 10.0
SHAPE = (3, 5)
# Which spot each point detects: ten spots, so a point's row runs into a second byte.
# Point 3 detects the most and no rule permits it: a layout must do without.
HITS = np.array(
    [
        [1, 0, 0, 1, 0],
        [1, 1, 0, 0, 0],
        [0, 1, 0, 0, 0],
        [0, 1, 0, 1, 0],
        [0, 0, 1, 1, 0],
        [0, 0, 1, 1, 0],
        [0, 0, 1, 0, 1],
        [0, 0, 0, 1, 1],
        [1, 0, 0, 0, 0],
        [0, 0, 1, 0, 0],
    ],
    dtype=bool,
)
CELLS = np.array([[0, 0], [1, 2], [2, 4], [0, 3], [1, 2]])
CONFIGURED = np.array([False, False, False, False, True])
USABLE = np.array([True, True, True, False, False])


def bytes_of(text: str, dtype: str) -> np.ndarray:
    """A packed field's values."""
    return np.frombuffer(base64.b64decode(text), dtype=dtype)


def small() -> dr.ReleaseRecords:
    """Ten spots and five points: point p detects spot s, where HITS[s, p], at s + p / 4 seconds."""
    spots, points = HITS.shape
    when = np.arange(spots)[:, None] + np.arange(points)[None, :] / 4.0
    first = np.where(HITS, when, np.inf)
    # The room is last above the limit at 20 + s seconds; spot 9 runs too short to show it.
    last = np.repeat((20.0 + np.arange(spots))[:, None], LEVELS.size, axis=1)
    return dr.ReleaseRecords(
        levels=LEVELS,
        first_reach=np.repeat(first[:, :, None], LEVELS.size, axis=2),
        peak=np.where(HITS, 10.0 * LEVELS[-1], 0.0),
        peak_time=np.where(HITS, when, np.inf),
        room_last_above=last,
        room_peak=np.full(spots, 10.0 * LEVELS[-1]),
        room_peak_time=np.full(spots, 5.0),
        run_end=np.where(np.arange(spots) == 9, 60.0, 600.0),
        spot_centre=np.stack([0.1 + np.arange(spots) * 0.5, np.full(spots, 0.3)], 1),
        point_configured=CONFIGURED,
        class_limit=100.0,
        hold=60.0,
        default_floor=FLOOR,
        tolerance=10.0,
        size_range=(0.1, 10.0),
        point_centre=np.stack([CELLS[:, 1] + 0.5, CELLS[:, 0] + 0.5], axis=1),
        point_usable=USABLE,
        frame_interval=np.full(spots, 0.5),
    )


def seen_in(data: dict) -> np.ndarray:
    """[points, spots] bool, as the page reads it: bit 7 - s % 8 of byte s // 8 of a point's row."""
    packed, spots = bytes_of(data["reach"], "u1"), len(data["spots"])
    stride = -(-spots // 8)
    return np.array(
        [
            [bool(packed[p * stride + s // 8] >> (7 - s % 8) & 1) for s in range(spots)]
            for p in range(len(data["pts"]))
        ]
    )


def differing(data: dict, records: dr.ReleaseRecords, cells: np.ndarray) -> set[str]:
    """The records' fields of a data file that are not the records' own.

    What each point detects is read here from the records' peaks, not through
    the reference: a point detects a unit release when its peak reaches the
    floor.
    """
    wrong = set()
    ny, nx = data["ny"], data["nx"]
    seen = (records.peak >= records.default_floor).T
    if not np.array_equal(seen_in(data), seen):
        wrong.add("reach")
    value = bytes_of(data["val"], "u1").reshape(ny, nx)
    packed = bytes_of(data["ok"], "u1")
    allowed = [bool(packed[k >> 3] >> (7 - (k & 7)) & 1) for k in range(ny * nx)]
    want_value, want_allowed = np.zeros((ny, nx), int), np.zeros((ny, nx), bool)
    for p, (j, i) in enumerate(cells):
        want_value[j, i] = max(want_value[j, i], min(int(seen[p].sum()) + 1, 255))
        want_allowed[j, i] |= bool(records.point_usable[p])
    if not np.array_equal(value, want_value):
        wrong.add("val")
    if allowed != want_allowed.ravel().tolist():
        wrong.add("ok")
    if data["usable"] != "".join(str(int(u)) for u in records.point_usable):
        wrong.add("usable")
    for name, want in (("pts", records.point_centre), ("spots", records.spot_centre)):
        if np.abs(np.array(data[name]) - want).max() > 5.1e-4:
            wrong.add(name)
    index = {tuple(p): n for n, p in reversed(list(enumerate(data["pts"])))}
    configured = np.nonzero(records.point_configured)[0].tolist()
    best = dr.greedy(records, len(data["best"]), records.default_floor, sf.SIZE).sensors
    if data["conf"] != [data["pts"][p] for p in configured]:
        wrong.add("conf")
    if data["best"] != [data["pts"][p] for p in best]:
        wrong.add("best")
    if any(data["usable"][index[tuple(p)]] != "1" for p in data["best"]):
        wrong.add("best")
    for name, layout in (("tb", best), ("tc", configured)):
        times = dr.detection_times(records, layout, records.default_floor, sf.SIZE)
        for row, p, want in zip(data[name], layout, times.T, strict=True):
            for s, (t, exact) in enumerate(zip(row, want, strict=True)):
                right = abs(t - exact) <= 0.0501 if seen[p, s] else t == -1
                if not right:
                    wrong.add(name)
    clean = dr.clean_times(records, sf.SIZE)
    for t, exact in zip(data["clean"], clean, strict=True):
        right = t is None if np.isinf(exact) else abs(t - exact) <= 0.0501
        if not right:
            wrong.add("clean")
    return wrong


def packed_small() -> dict:
    """The small records' fields, through JSON as a page reads them."""
    data = {"ny": SHAPE[0], "nx": SHAPE[1], **sd.layouts(small(), CELLS, SHAPE)}
    return json.loads(json.dumps(data))


def turned(data: dict, field: str, bit: int) -> dict:
    """The data with one bit of a packed field turned."""
    raw = bytearray(base64.b64decode(data[field]))
    raw[bit // 8] ^= 1 << (7 - bit % 8)
    return {**data, field: base64.b64encode(bytes(raw)).decode()}


def grey_of(data_uri: str) -> np.ndarray:
    """An 8-bit grey PNG's pixels, read by its chunks; every checksum is checked."""
    head, body = data_uri.split(",", 1)
    assert head == "data:image/png;base64"
    stream = io.BytesIO(base64.b64decode(body))
    assert stream.read(8) == b"\x89PNG\r\n\x1a\n"
    chunks = {}
    while True:
        size, kind = struct.unpack(">I4s", stream.read(8))
        content = stream.read(size)
        assert struct.unpack(">I", stream.read(4))[0] == zlib.crc32(kind + content)
        chunks[kind] = content
        if kind == b"IEND":
            break
    columns, rows, depth, colour, *rest = struct.unpack(">IIBBBBB", chunks[b"IHDR"])
    assert (depth, colour, rest) == (8, 0, [0, 0, 0])
    lines = np.frombuffer(zlib.decompress(chunks[b"IDAT"]), "u1").reshape(rows, -1)
    assert lines.shape[1] == columns + 1 and not lines[:, 0].any()
    return lines[:, 1:]


@pytest.mark.unit
class TestTheRecordsFields:
    """The fields read from a batch file, on ten spots and five points."""

    def test_every_field_unpacks_to_the_records(self) -> None:
        data = packed_small()
        assert differing(data, small(), CELLS) == set()
        # What the hand-set records say, without the reference: three usable
        # points, taken by the spots each adds; the last spot not shown clean.
        assert data["best"] == [[4.5, 2.5], [0.5, 0.5], [2.5, 1.5]]
        assert data["conf"] == [[2.5, 1.5]]
        assert data["tb"][1] == [0, 1, -1, -1, -1, -1, -1, -1, 8, -1]
        assert data["clean"] == [*(20.5 + s for s in range(9)), None]
        # Two points share a cell: the most either sees, and usable if one is.
        assert bytes_of(data["val"], "u1").reshape(SHAPE)[1, 2] == 4

    @pytest.mark.parametrize("bit", [0, 9, 17, 79 - 6])
    def test_a_single_bit_turned_in_the_visibility_is_found(self, bit: int) -> None:
        """Planted: each is a spot's bit, not the filling at the end of a point's row."""
        assert bit % 16 < 10
        data = packed_small()
        assert differing(turned(data, "reach", bit), small(), CELLS) == {"reach"}

    def test_a_single_bit_turned_elsewhere_is_found(self) -> None:
        data = packed_small()
        assert differing(turned(data, "ok", 7), small(), CELLS) == {"ok"}
        assert differing(turned(data, "val", 7), small(), CELLS) == {"val"}


@pytest.mark.unit
class TestTheFlowsFields:
    """The velocity, the eddy viscosity and the plume."""

    def test_the_air_unpacks_to_the_cell_centres(self) -> None:
        rng = np.random.default_rng(124)
        ny, nx = 4, 6
        u, v = rng.uniform(-2, 2, (ny, nx + 1)), rng.uniform(-2, 2, (ny + 1, nx))
        nut = rng.uniform(0.0, 0.04, (ny, nx))
        data = sd.air(u, v, nut)
        for j in range(ny):
            for i in range(nx):
                k = j * nx + i
                assert bytes_of(data["u"], "<i2")[k] / data["us"] == pytest.approx(
                    (u[j, i] + u[j, i + 1]) / 2, abs=0.51 / data["us"]
                )
                assert bytes_of(data["v"], "<i2")[k] / data["us"] == pytest.approx(
                    (v[j, i] + v[j + 1, i]) / 2, abs=0.51 / data["us"]
                )
                assert bytes_of(data["nut"], "<i2")[k] / 1e6 == pytest.approx(
                    min(nut[j, i], 0.03), abs=0.51e-6
                )

    def test_a_speed_that_does_not_fit_is_refused(self) -> None:
        """Cut at the int16's end it would be drawn as if solved."""
        u = np.zeros((2, 3))
        u[0, :2] = 2.2
        with pytest.raises(ValueError, match="u does not fit"):
            sd.air(u, np.zeros((3, 2)), np.zeros((2, 2)))
        u[0, :2] = np.nan
        with pytest.raises(ValueError, match="u does not fit"):
            sd.air(u, np.zeros((3, 2)), np.zeros((2, 2)))

    def test_the_plume_is_the_nearest_frames_on_the_logarithmic_scale(self) -> None:
        """A frame every 0.4 s from 10 s before the release; each cell a level of its own."""
        times = np.arange(0.0, 80.0, 0.4) - 10.0
        ny, nx = 2, 3
        cell = np.arange(ny * nx).reshape(ny, nx)
        ratio = 10.0 ** (-2.0 + 0.7 * cell[None] + times[:, None, None] / 40.0)
        ratio[:, 0, 0] = 0.0
        found = sd.plume(times, ratio)
        assert found["n"] == 64 and found["cols"] == 8 and len(found["t"]) == 64
        grey = grey_of(found["img"])
        assert grey.shape == (8 * ny, 8 * nx)
        for n, wanted in enumerate([-1.5, 0.0, *range(1, 63)]):
            t = min(times, key=lambda q, w=wanted: abs(q - w))
            assert found["t"][n] == pytest.approx(t, abs=0.0051)
            frame = grey[n // 8 * ny :, n % 8 * nx :][:ny, :nx][::-1]
            level = (0.7 * cell + t / 40.0) / 5.0
            level[0, 0] = 0.0
            want = np.clip(level, 0.0, 1.0) * 255.0
            assert np.abs(frame.astype(float) - want).max() <= 0.5 + 1e-9


@pytest.mark.unit
class TestTheDrawing:
    """The room's parts, against the configuration files read by hand."""

    def designed(self) -> SimConfig:
        return SimConfig(CONFIGS / "clean_room_vents.yaml")

    def test_the_vents_are_the_files(self) -> None:
        """Ends, direction and words; the words outside the machine, beside the opening."""
        found = {v["t"]: v for v in sd.drawing(self.designed(), None)["vents"]}
        assert found["fan in"]["p"] == [1.5, 0.2, 1.5, 1.4]
        assert found["fan out"]["p"] == [1.6, 2.0, 2.2, 2.0]
        assert found["exhaust"]["p"] == [5.6, 1.0, 5.6, 1.4]
        assert {k: v["kind"] for k, v in found.items()} == {
            "fan in": "out",
            "fan out": "in",
            "exhaust": "out",
        }
        assert found["fan in"]["at"][0] < 1.5 and found["fan in"]["al"] == "right"
        assert found["exhaust"]["at"][0] > 5.6 and found["exhaust"]["al"] == "left"

    def test_what_the_failed_room_lost(self) -> None:
        failed = SimConfig(CONFIGS / "clean_room_vents_failed.yaml")
        assert sd.lost(failed, self.designed()) == [
            {"p": [3.4, 3.0, 4.8, 3.0], "t": "filters missing"},
            {"p": [2.4, 0.0, 2.95, 0.0], "t": "blocked"},
            {"p": [4.6, 0.0, 4.9, 0.0], "t": "blocked"},
        ]
        assert sd.drawing(self.designed(), None)["gone"] == []
        assert sd.lost(self.designed(), self.designed()) == []

    def test_the_openings_and_the_machines_are_the_files(self) -> None:
        path = CONFIGS / "clean_room_vents_failed.yaml"
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        room = sd.drawing(SimConfig(path), self.designed())
        assert {b["name"]: b["span"] for b in room["boundaries"]} == {
            name: [b["x_start"], b["x_end"]]
            if b["location"] in ("top", "bottom")
            else [b["y_start"], b["y_end"]]
            for name, b in raw["boundaries"].items()
            if b["location"] != "obstacle"
        }
        assert {o["name"]: o["box"] for o in room["obstacles"]} == {
            o["name"]: [o["x_start"], o["x_end"], o["y_start"], o["y_end"]]
            for o in raw["obstacles"]
        }


@pytest.mark.unit
def test_the_check_refuses_a_file_that_differs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Written, current; one character changed, or absent: exit 1."""
    monkeypatch.setattr(sd, "build", lambda room: f"window.{room.variable}={{}};")
    arguments = ["--out", str(tmp_path), "--only", "failed"]
    assert sd.main([*arguments, "--check"]) == 1
    assert sd.main(arguments) == 0
    assert sd.main([*arguments, "--check"]) == 0
    path = tmp_path / "crb-data.js"
    path.write_bytes(path.read_bytes().replace(b"{", b"["))
    assert sd.main([*arguments, "--check"]) == 1
    assert "not what the records give" in capsys.readouterr().out


@pytest.mark.integration
@pytest.mark.parametrize("name", sorted(sd.ROOMS))
def test_a_rooms_file_unpacks_to_its_records_and_run(name: str) -> None:
    """The file ``build`` writes, every field against the batch file and the run file.

    The records and run files are local (``results/``): the test skips where
    they are absent.
    """
    room = sd.ROOMS[name]
    if not (room.records.is_file() and room.run.is_file()):
        pytest.skip(f"{room.records.name} or {room.run.name} is not here")
    text = sd.build(room)
    assert text.startswith(f"window.{room.variable}={{") and text.endswith("};")
    data = json.loads(text[text.index("=") + 1 : -1])
    read = sf.room_records(room.records, room.batch, room.designed)
    assert differing(data, read.records, read.cells) == set()
    middle = len(data["pts"]) // 2 * -(-len(data["spots"]) // 8) * 8
    planted = turned(data, "reach", middle)
    assert differing(planted, read.records, read.cells) == {"reach"}
    # The flow and the frames, from the run file's own arrays.
    fingerprint = str(read.attrs["flow_fingerprint"])
    assert fingerprint in RunFile(room.run).flow_fingerprints()
    ny, nx = data["ny"], data["nx"]
    with h5py.File(room.run, "r") as handle:
        state = handle["flow"][fingerprint]
        u, v = state["u_faces"][()], state["v_faces"][()]
        nut = state["nu_t"][()]
        times = handle["transport/times"][()] - 10.0
        grey = grey_of(data["plume"]["img"])
        for n in (0, 1, 31, 63):
            k = int(np.abs(times - data["plume"]["t"][n]).argmin())
            channel = sum(
                np.nan_to_num(handle[f"transport/C_{c}"][k]) for c in (2, 3, 4)
            )
            level = (np.log10(np.maximum(channel / 3520.0, 1e-9)) + 2.0) / 5.0
            frame = grey[n // 8 * ny :, n % 8 * nx :][:ny, :nx][::-1]
            want = np.clip(level, 0.0, 1.0) * 255.0
            assert np.abs(frame.astype(float) - want).max() <= 0.5 + 1e-6
    for field, want in (
        ("u", (u[:, 1:] + u[:, :-1]) / 2),
        ("v", (v[1:] + v[:-1]) / 2),
    ):
        unpacked = bytes_of(data[field], "<i2").reshape(ny, nx) / data["us"]
        assert np.abs(unpacked - want).max() <= 0.51 / data["us"]
    unpacked = bytes_of(data["nut"], "<i2").reshape(ny, nx) / 1e6
    assert np.abs(unpacked - np.minimum(nut, 0.03)).max() <= 0.51e-6
