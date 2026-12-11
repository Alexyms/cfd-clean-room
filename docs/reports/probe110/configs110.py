"""Write prompt 110's nine copies of the dust release, one per release position.

Usage, under WSL2 from the repository root (``results/builder108/py.sh``, so the
base path resolves to its ``/mnt/c/...`` form, as the file of record's does):

    python docs/reports/probe110/configs110.py

Each copy is ``configs/scenario_equipment_dust.yaml`` with the source's box, the
event's name and the base path (made absolute) changed, and ``solver.backend``
set to ``cuda``: the runs are the device's, and the runner takes its backend from
the file, as prompt 108's ``dust_320x120`` run of record did
(``results/builder108/configs/cuda/dust_320x120.yaml``). The boxes are 0.1 by
0.1 m, named by their left edge x and their foot y in centimetres (Alex,
2026-11-15). The copies go to ``results/builder110/configs/``.

The script refuses a box whose edges are not on the cell faces of the base
file's grid, and checks that the copy at 3.8 m differs from the file of record's
scenario file in the event's name alone.
"""

import json
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from src.config import SimConfig  # noqa: E402 -- follows sys.path.insert
from src.mesh import Mesh  # noqa: E402

SOURCE = ROOT / "configs" / "scenario_equipment_dust.yaml"
RECORD_CONFIG = (
    ROOT / "results" / "builder108" / "configs" / "cuda" / "dust_320x120.yaml"
)
OUT = ROOT / "results" / "builder110" / "configs"
BACKEND = "cuda"
SIDE = 0.1
# (left edge x, foot y), metres: the nine positions of the deferred row.
POSITIONS = (
    (1.6, 2.0),
    (2.1, 2.0),
    (3.3, 2.0),
    (3.8, 2.0),
    (4.3, 2.0),
    (5.1, 2.0),
    (5.4, 2.0),
    (6.5, 0.9),
    (7.4, 0.9),
)
CONTROL = (3.8, 2.0)
FACE_ATOL = 1.0e-9


def run_name(x: float, y: float) -> str:
    """A position's run and event name: dust_x<cm>_y<cm>."""
    return f"dust_x{round(x * 100):03d}_y{round(y * 100):03d}"


def names() -> tuple[str, ...]:
    """The nine runs' names, the control first."""
    rest = [p for p in POSITIONS if p != CONTROL]
    return tuple(run_name(*p) for p in (CONTROL, *rest))


def label(name: str) -> str:
    """A run's position as the tables print it, e.g. '3.8'."""
    x = int(name.split("_")[1][1:])
    return f"{x / 100:g}"


def copy_of(x: float, y: float) -> dict:
    """The scenario mapping for the box with its bottom-left corner at (x, y)."""
    mapping = yaml.safe_load(SOURCE.read_text(encoding="utf-8"))
    base = (SOURCE.parent / mapping["scenario"]["base"]).resolve()
    mapping["scenario"]["base"] = str(base)
    (event,) = mapping["scenario"]["events"]
    event["name"] = run_name(x, y)
    event["source"]["x_start"] = round(x, 6)
    event["source"]["x_end"] = round(x + SIDE, 6)
    event["source"]["y_start"] = round(y, 6)
    event["source"]["y_end"] = round(y + SIDE, 6)
    mapping["solver"]["backend"] = BACKEND
    return mapping


def main() -> int:
    """Write the nine copies, check each loads and lies on faces; return 0."""
    OUT.mkdir(parents=True, exist_ok=True)
    for name in names():
        x, y = (int(part[1:]) / 100 for part in name.split("_")[1:])
        mapping = copy_of(x, y)
        path = OUT / f"{name}.yaml"
        path.write_text(
            yaml.safe_dump(mapping, sort_keys=False, default_flow_style=False),
            encoding="utf-8",
        )
        config = SimConfig(path)
        mesh = Mesh(config)
        box = mapping["scenario"]["events"][0]["source"]
        for key, faces in (
            ("x_start", mesh.x),
            ("x_end", mesh.x),
            ("y_start", mesh.y),
            ("y_end", mesh.y),
        ):
            if not np.isclose(faces, box[key], rtol=0.0, atol=FACE_ATOL).any():
                raise SystemExit(f"{name}: {key} {box[key]} is not on a cell face")
        print(
            f"wrote {path}: box {box['x_start']}-{box['x_end']} x "
            f"{box['y_start']}-{box['y_end']} on {mesh.x.size - 1}x{mesh.y.size - 1}"
        )

    record = yaml.safe_load(RECORD_CONFIG.read_text(encoding="utf-8"))
    control = yaml.safe_load((OUT / f"{run_name(*CONTROL)}.yaml").read_text("utf-8"))
    differ = sorted(_differences(record, control))
    if differ != ["scenario.events[0].name"]:
        raise SystemExit(
            f"the control differs from the record's scenario file in {differ}, "
            "not the event's name alone"
        )
    (OUT / "control_vs_record.json").write_text(json.dumps(differ) + "\n")
    print("the control differs from the record's scenario file in:", differ)
    return 0


def _differences(a: object, b: object, where: str = "") -> list[str]:
    """The dotted keys at which two loaded YAML mappings differ."""
    if isinstance(a, dict) and isinstance(b, dict):
        out: list[str] = []
        for key in sorted(set(a) | set(b)):
            sub = f"{where}.{key}" if where else str(key)
            if key not in a or key not in b:
                out.append(sub)
            else:
                out += _differences(a[key], b[key], sub)
        return out
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        out = []
        for i, (x, y) in enumerate(zip(a, b, strict=True)):
            out += _differences(x, y, f"{where}[{i}]")
        return out
    return [] if a == b else [where]


if __name__ == "__main__":
    sys.exit(main())
