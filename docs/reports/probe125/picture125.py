"""Draw the room's flow at the end of prompt 125's long run.

    python docs/reports/probe125/picture125.py

Reads ``results/builder125/long.jsonl`` and ``slices.bin``, the velocity at the cell
centres of one vertical and one horizontal plane, and writes
``docs/reports/probe125/flow125.png``.
"""

import json
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parents[2] / "results" / "builder125"
BOX_COLOUR = "#8a8a86"
INK = "#2b2b29"
# Cells between arrows, and the speed the colours stop at, m/s: the returns' own.
ARROW_STEP = 10
FASTEST = 1.25


def draw(
    axes: plt.Axes,
    across: np.ndarray,
    along: np.ndarray,
    speed: np.ndarray,
    cell: float,
) -> mpl.image.AxesImage:
    """Draw one plane: the air's whole speed in colour, its in-plane part as arrows.

    across, along: the in-plane velocity to the right and upward, m/s, one value per
    cell, the first row at the bottom, NaN in a box. cell: the cell size, m.
    """
    rows, columns = speed.shape
    colours = mpl.colormaps["Blues"].copy()
    colours.set_bad(BOX_COLOUR)
    image = axes.imshow(
        np.ma.masked_invalid(speed),
        origin="lower",
        extent=(0.0, columns * cell, 0.0, rows * cell),
        cmap=colours,
        vmin=0.0,
        vmax=FASTEST,
        interpolation="nearest",
    )
    half = ARROW_STEP // 2
    pick = (slice(half, None, ARROW_STEP), slice(half, None, ARROW_STEP))
    x = (np.arange(columns) + 0.5) * cell
    y = (np.arange(rows) + 0.5) * cell
    axes.quiver(
        x[pick[1]],
        y[pick[0]],
        across[pick],
        along[pick],
        color=INK,
        angles="xy",
        scale_units="xy",
        scale=4.0,
        width=0.0013,
    )
    axes.set_aspect("equal")
    return image


def main() -> None:
    """Draw both planes into one figure."""
    record = json.loads((RESULTS / "long.jsonl").read_text("utf-8").splitlines()[-1])
    nx, ny, nz = record["grid"]
    cell = record["cell_size"]
    values = np.fromfile(RESULTS / "slices.bin", dtype=np.float32)
    upright = values[: nz * nx * 3].reshape(nz, nx, 3)
    level = values[nz * nx * 3 :].reshape(ny, nx, 3)
    figure, (top, bottom) = plt.subplots(
        2, 1, figsize=(9.5, 11.0), height_ratios=(3, 6), layout="constrained"
    )
    draw(top, upright[..., 0], upright[..., 2], np.linalg.norm(upright, axis=2), cell)
    image = draw(
        bottom, level[..., 0], level[..., 1], np.linalg.norm(level, axis=2), cell
    )
    y = (record["slice_row_y"] + 0.5) * cell
    z = (record["slice_row_z"] + 0.5) * cell
    top.set_title(f"Upright plane at depth y = {y:.2f} m", loc="left", color=INK)
    bottom.set_title(f"Level plane at height z = {z:.2f} m", loc="left", color=INK)
    top.set_ylabel("Height z, m")
    bottom.set_ylabel("Depth y, m")
    bottom.set_xlabel("Along the room x, m")
    figure.colorbar(
        image,
        ax=(top, bottom),
        orientation="horizontal",
        fraction=0.03,
        extend="max",
        label="Speed of the air, m/s (boxes in grey; arrows show the in-plane part)",
    )
    figure.savefig(HERE / "flow125.png", dpi=150)


if __name__ == "__main__":
    main()
