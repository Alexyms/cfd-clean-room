"""Read Lai and Nazaroff's (2000) figure 4 off the page, for VAL-025 (prompt 121).

The paper is a licensed copy, kept in docs/references/ and never committed;
this script renders its page 473 at 600 dpi (PyMuPDF), calibrates each panel's
axes from its frame (the frames sit on whole decades: panels (a) and (b) from
0.1 down to 1e-6 cm/s, panel (c) from 1 down to 1e-5 cm/s; panels (a) and (c)
from 0.001 to 10 um, panel (b) from 0.001 um at 285 pixels a decade) and reads
each curve's centre row at chosen diameters by its grey: black for u* = 3
cm/s, mid grey for 1 cm/s, light grey for 0.3 cm/s. The values it writes,
records/fig4_digitized.json, are what tests/test_particles.py reads; the
rendering is not committed.

    python docs/reports/probe121/digitize_fig4.py PDF
"""

import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "records" / "fig4_digitized.json"
DPI = 600
PAGE = 10  # page 473 of the issue, the eleventh of the paper

# Per panel: x pixel of 0.001 um and pixels per decade; y pixel of the top
# frame, its decade, and pixels per decade (from the frames' centre rows).
PANELS = {
    "vertical": {
        "x0": 849.5,
        "x_decade": 286.4,
        "y_top": 458.5,
        "top": -1.0,
        "y_decade": 264.8,
    },
    "downward": {
        "x0": 1995.0,
        "x_decade": 285.0,
        "y_top": 458.5,
        "top": -1.0,
        "y_decade": 264.8,
    },
    "upward": {
        "x0": 849.5,
        "x_decade": 286.4,
        "y_top": 1782.5,
        "top": 0.0,
        "y_decade": 263.6,
    },
}
# Grey bands of the three curves (the darkest pixel of a run across the line).
CURVES = {"0.03": (0, 70), "0.01": (95, 155), "0.003": (165, 210)}
# Diameters read, um, by panel: where the panel's curves are on the plot and
# clear of the labels' boxes and pointers.
DIAMETERS = {
    "vertical": [0.1, 0.2, 0.3, 0.5, 1.0, 2.0, 3.0],
    "downward": [0.005, 0.01, 0.02, 0.05, 0.1, 0.15],
    "upward": [0.01, 0.05, 0.1, 0.3, 0.5, 1.0, 2.0, 3.0, 5.0],
}


def runs(column: np.ndarray, first: int) -> list[tuple[int, int, int]]:
    """Runs of non-white pixels down a column: (top row, bottom row, darkest grey)."""
    marked = np.nonzero(column < 235)[0]
    out: list[list[int]] = []
    for i in marked:
        if out and i - out[-1][1] <= 2:
            out[-1][1] = int(i)
        else:
            out.append([int(i), int(i)])
    return [(a + first, b + first, int(column[a : b + 1].min())) for a, b in out]


def trace(
    image: np.ndarray, panel: str, curve: str, start: float = 0.002, step: int = 1
) -> dict[int, float]:
    """A curve's centre row at every column it is seen in, traced from the left.

    Starts at 0.002 um, where the three lines are apart and unlabelled, with
    the run of the curve's grey there, and steps a column at a time to the run
    of that grey nearest the row the last 40 rows seen extend to, within 12
    pixels and one and a half more for each column since it was last seen; a column where none is found (a
    label's box, a pointer, or a darker line drawn over it) keeps no row, and
    the trace goes on from the last row seen.
    """
    p = PANELS[panel]
    low, high = CURVES[curve]
    # Clear of the frames and their ticks.
    top = int(p["y_top"]) + 16
    bottom = int(p["y_top"] + 5 * p["y_decade"]) - 16
    x_start = round(p["x0"] + (math.log10(start) + 3.0) * p["x_decade"])
    x_end = round(p["x0"] + 4.0 * p["x_decade"]) - 6 if step > 0 else int(p["x0"]) + 6

    def candidates(x: int) -> list[float]:
        return [
            0.5 * (a + b)
            for a, b, grey in runs(image[top:bottom, x], top)
            if low <= grey <= high and 8 <= b - a + 1 <= 30
        ]

    first = sorted(candidates(x_start))
    if not first:
        return {}
    order = {"0.03": 0, "0.01": len(first) // 2, "0.003": -1}[curve]
    rows: dict[int, float] = {x_start: first[order]}
    last = x_start
    for x in range(x_start + step, x_end, step):
        # The row expected here: the straight line through the last 40 rows
        # seen, so that a box's horizontal edge, which the line crosses at a
        # slope, is not taken for it; the window widens with the columns since
        # the line was last seen, so the trace finds it again past a box or a
        # pointer.
        seen = sorted(rows, key=lambda c: abs(c - x))[:40]
        if len(seen) >= 5:
            slope, intercept = np.polyfit(seen, [rows[c] for c in seen], 1)
            expected = slope * x + intercept
        else:
            expected = rows[last]
        reach = 12 + 1.5 * abs(x - last)
        near = [c for c in candidates(x) if abs(c - expected) <= reach]
        if near:
            rows[x] = min(near, key=lambda c: abs(c - expected))
            last = x
    return rows


def read(image: np.ndarray, panel: str, diameter: float) -> dict[str, float]:
    """Each curve's value at a diameter, cm/s, where its trace saw the column.

    The upward panel's curves fall to a least value near 0.1 um and rise again
    under settling, where the three lie on one another: they are traced from
    the left up to 0.15 um, and the black line, the one left visible, from the
    right (8 um) down to 0.3 um.
    """
    p = PANELS[panel]
    x = round(p["x0"] + (math.log10(diameter) + 3.0) * p["x_decade"])
    found = {}
    for name in CURVES:
        if panel == "upward" and diameter > 0.15:
            if name != "0.03" or diameter < 0.3:
                continue
            rows = TRACES.setdefault(
                (panel, name, "right"), trace(image, panel, name, 8.0, -1)
            )
        else:
            rows = TRACES.setdefault((panel, name), trace(image, panel, name))
        seen = [rows[c] for c in range(x - 2, x + 3) if c in rows]
        if len(seen) >= 3:
            y = float(np.median(seen))
            found[name] = 10.0 ** (p["top"] - (y - p["y_top"]) / p["y_decade"])
    return found


TRACES: dict[tuple[str, ...], dict[int, float]] = {}


def main() -> None:
    import pymupdf
    from PIL import Image

    page = pymupdf.open(sys.argv[1])[PAGE]
    pixmap = page.get_pixmap(dpi=DPI)
    image = np.asarray(
        Image.frombytes("RGB", (pixmap.width, pixmap.height), pixmap.samples).convert(
            "L"
        )
    ).astype(int)
    points = []
    for panel, diameters in DIAMETERS.items():
        for d in diameters:
            for u_star, v in read(image, panel, d).items():
                points.append(
                    {
                        "surface": panel,
                        "diameter_um": d,
                        "u_star_m_s": float(u_star),
                        "deposition_cm_s": v,
                    }
                )
    OUT.write_text(
        json.dumps(
            {
                "source": "Lai and Nazaroff (2000), J. Aerosol Sci. 31(4), figure 4",
                "conditions": {
                    "temperature_K": 293.0,
                    "pressure_atm": 1.0,
                    "particle_density_kg_m3": 1000.0,
                },
                "method": "docs/reports/probe121/digitize_fig4.py, 600 dpi, frame calibration",
                "points": points,
            },
            indent=1,
        ),
        encoding="utf-8",
    )
    print(len(points), "points")


if __name__ == "__main__":
    main()
