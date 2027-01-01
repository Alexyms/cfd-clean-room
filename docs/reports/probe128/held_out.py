"""The planned and the normal layout, scored on releases kept out of their choice (prompt 128).

    python docs/reports/probe128/held_out.py            # writes held_out.json
    python docs/reports/probe128/held_out.py --check    # exit 1 if it is stale

No flow is solved and no release is run. Both layouts are chosen as prompt 126
chose them, from the quick estimates of the planned states
(``results/room_states/``, local), but on four fifths of the release spots; each
is then scored on the fifth left out, in the three rooms' full batches
(``results/decision/``, local). The parts are the site's draw
(``scripts/site_figures.py``, ``held_out``): one seed, five parts, 20 times over.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

import numpy as np

HERE = Path(__file__).resolve().parent
VALUES = HERE / "held_out.json"


def _tables126() -> ModuleType:
    """Prompt 126's tables script, for the three batches on one set of spots and places."""
    path = HERE.parent / "probe126" / "tables126.py"
    spec = importlib.util.spec_from_file_location("tables126", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


t126 = _tables126()
qe, rs, sf = t126.qe, t126.rs, t126.sf
LAYOUTS = ("planned", "normal")


def parts(spots: int) -> list[np.ndarray]:
    """The parts left out, in the site's order: FOLDS of them, REPEATS times over."""
    rng = np.random.default_rng(sf.SEED)
    return [
        fold
        for _ in range(sf.REPEATS)
        for fold in np.array_split(rng.permutation(spots), sf.FOLDS)
    ]


def spread(shares: list[float]) -> dict[str, float]:
    """The mean, standard deviation and range of some shares."""
    return {
        "mean": float(np.mean(shares)),
        "sd": float(np.std(shares, ddof=1)),
        "lowest": float(np.min(shares)),
        "highest": float(np.max(shares)),
    }


def score(
    planned: list[np.ndarray],
    normal: np.ndarray,
    rooms: dict[str, np.ndarray],
    counts: tuple[int, ...],
    left_out: list[np.ndarray],
) -> dict:
    """Each layout's shares on the parts left out of its choice.

    Parameters
    ----------
    planned : list of np.ndarray
        One [spots, places] bool per planned state, from the estimates.
    normal : np.ndarray
        Normal running's, one of ``planned``.
    rooms : dict of str to np.ndarray
        One [spots, places] bool per full batch, on the same spots and places.
    counts : tuple of int
        The layouts' sensors.
    left_out : list of np.ndarray
        The spots of each part.

    Returns
    -------
    dict
        By count, then room: each layout's ``spread`` on the parts, the
        ``spread`` of the planned layout's share less the normal one's in the
        same part, and ``planned_ahead``, the parts where it is the larger.
    """
    spots = normal.shape[0]
    shares: dict = {
        c: {r: {layout: [] for layout in LAYOUTS} for r in rooms} for c in counts
    }
    for part in left_out:
        kept = np.ones(spots, dtype=bool)
        kept[part] = False
        for count in counts:
            chosen = {
                "planned": qe.choose([s[kept] for s in planned], count),
                "normal": qe.choose([normal[kept]], count),
            }
            for room, detected in rooms.items():
                for layout, choice in chosen.items():
                    shares[count][room][layout].append(
                        qe.share(detected[~kept], choice.places)
                    )
    out: dict = {}
    for count, by_room in shares.items():
        out[str(count)] = {}
        for room, by_layout in by_room.items():
            gains = [
                p - n
                for p, n in zip(by_layout["planned"], by_layout["normal"], strict=True)
            ]
            out[str(count)][room] = {
                **{layout: spread(by_layout[layout]) for layout in LAYOUTS},
                "gain": spread(gains),
                "planned_ahead": sum(g > 0 for g in gains),
            }
    return out


def compute(out: Path = rs.OUT) -> dict:
    """Every number of section 3, with the shares in sample beside the held-out ones."""
    spec = qe.load_states(rs.STATES)
    rooms = t126.Rooms()
    many = rooms.usable.size
    seen = {
        state.name: rooms.estimated(
            rs.read(rs.record_path(out, state.name), spec)
        ).detected[:, :many]
        for state in spec.group(qe.PLANNED)
    }
    full = {name: made.detected[:, :many] for name, made in rooms.full.items()}
    left_out = parts(len(rooms.spots))
    counts = tuple(spec.counts)
    in_sample = {
        str(count): {
            room: {
                "planned": qe.share(
                    detected, qe.choose(list(seen.values()), count).places
                ),
                "normal": qe.share(
                    detected, qe.choose([seen[spec.normal]], count).places
                ),
            }
            for room, detected in full.items()
        }
        for count in counts
    }
    return {
        "spots": len(rooms.spots),
        "places": int(many),
        "states": list(seen),
        "parts": len(left_out),
        "in_sample": in_sample,
        "held_out": score(
            list(seen.values()), seen[spec.normal], full, counts, left_out
        ),
    }


def main(argv: list[str]) -> int:
    """Write the numbers, or check them; the exit status."""
    text = json.dumps(compute(), indent=1) + "\n"
    if "--check" in argv:
        current = VALUES.is_file() and VALUES.read_text(encoding="utf-8") == text
        print("current" if current else f"stale: {VALUES.name}")
        return int(not current)
    VALUES.write_text(text, encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
