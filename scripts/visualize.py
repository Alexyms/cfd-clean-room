"""Draw the Phase 7 scenario frames as stills and videos, and the deposition figure.

The drawing side of the renderer. What a frame shows comes from
``scripts/visual_frames.py``, which reads the run files and derives it; this
script only draws. A frame is the room at its true 8 by 3 proportion with
the 0.5 um channel over its ISO 14644-1 Class 5 limit on one logarithmic
scale for every scenario, the limit's line, the moving air as short fading
trails of tracers carried by the flow state in force at the air's speed
times the playback speed, the two sensor layouts (the original four circles,
the best four squares; lit filled, dark hollow) and, under the room, a strip with a
row per layout: its first alarm and its sensors' states up to now, the
event's span shaded.

Run under WSL2 (the run files' ``scenario.base`` is a ``/mnt/c/...`` path):

    python scripts/visualize.py stills                    # all five
    python scripts/visualize.py stills --scenario door --at 12.5
    python scripts/visualize.py videos                    # results/site_assets/videos/
    python scripts/visualize.py deposition                # docs/reports/phase7_deposition.png
    python scripts/visualize.py table                     # the control table
    python scripts/visualize.py table --check docs/reports/phase7_site_assets.md
"""

from __future__ import annotations

import argparse
import itertools
import math
import sys
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import replace
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.collections import LineCollection
from matplotlib.colors import LogNorm
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

sys.path.insert(0, str(Path(__file__).resolve().parent))

import visual_frames as vf

OUT_DIR = vf.REPO_ROOT / "results" / "site_assets"
TABLE_BEGIN = "<!-- visualize table begin -->"
TABLE_END = "<!-- visualize table end -->"
DPI = 100
# Colours: the sensor's on state is the Okabe-Ito blue, which no part of the
# warm concentration map reaches; equipment is a mid grey the map does not
# use either. Off is hollow, so the state reads without colour too.
ON_COLOUR = "#0072B2"
OFF_FILL = "white"
EDGE = "#1a1a1a"
SOLID_COLOUR = "#8c8c8c"
# The tracers: dark grey on clear air, white inside the plume, where grey
# would vanish into the dark end of the map. White is drawn a little stronger
# because it crosses the map's darkest colours, where a faint line is lost.
TRACER_DARK = (0.28, 0.33, 0.38)
TRACER_LIGHT = (1.0, 1.0, 1.0)
TRACER_DARK_ALPHA = 0.5
TRACER_LIGHT_ALPHA = 0.65
# Butt caps: round caps bead where a trail's segments overlap.
TRAIL_WIDTH = 1.3
EVENT_COLOUR = "#1a1a1a"
SHADE = "#e6e6e6"
MARKERS = {vf.CONFIGURED: "o", vf.SEARCHED: "s"}
# The deposition figure's two classes: categorical slots 1 and 2 of the
# dataviz reference palette, checked for colour-blind separation (protan
# Delta E 26.6); the orange's contrast on white is 2.88, so each pair carries a
# text label and the report a table.
DEPOSITION_COLOURS = ("#257de0", "#f47230")
DEPOSITION_PATH = vf.REPO_ROOT / "docs" / "reports" / "phase7_deposition.png"
# Text sizes in points at 100 dpi; the smallest is about 10 pixels high when
# the 1280-pixel frame is shown 640 wide.
TITLE_PT = 22
BIG_PT = 18
TEXT_PT = 15
SMALL_PT = 14
# The frame's regions, in pixels of the 1280x720 frame, from the bottom left.
ROOM_PX = (30, 248, 1016, 381)  # left, bottom, width, height: 8 by 3
COLOURBAR_PX = (1150, 268, 18, 300)
STRIP_PX = (400, 58, 646, 150)
LABELS_PX = (30, 58, 360, 150)
LEGEND_PX = (1080, 58, 190, 150)
# What the best four were chosen for: none of these scenarios (prompt 123).
SEARCHED_NOTE = "Best four: placed to detect small releases in normal operation."
NOTE_PX = (30, 14)  # left, bottom


def _axes(
    fig: Figure, px: tuple[float, float, float, float], size: tuple[int, int]
) -> Axes:
    """An axes at the pixel rectangle PX of a figure SIZE pixels."""
    width, height = size
    left, bottom, w, h = px
    return fig.add_axes((left / width, bottom / height, w / width, h / height))


def _seconds(value: float) -> str:
    """A latency for the frame: two decimals below 10 s, one above."""
    return f"{value:.2f} s" if value < 10.0 else f"{value:.1f} s"


class FrameRenderer:
    """Draw a scenario's frames on one figure, updated in place per instant.

    Parameters
    ----------
    scenario : visual_frames.ScenarioFrames
        The derived frames.
    settings : visual_frames.Settings
        The renderer's settings.
    """

    def __init__(self, scenario: vf.ScenarioFrames, settings: vf.Settings) -> None:
        self.scenario = scenario
        self.settings = settings
        self.entry = settings.scenario(scenario.name)
        self.size = (settings.width, settings.height)
        first_onset = min(onset for _, onset in scenario.onsets)
        self.start = max(float(scenario.times[0]), first_onset - settings.lead)
        self.end = scenario.t_final if self.entry.end is None else self.entry.end
        self.fig = plt.figure(
            figsize=(settings.width / DPI, settings.height / DPI), dpi=DPI
        )
        self.fig.patch.set_facecolor("white")
        self._contour = None
        self.tracers: vf.Tracers | None = None
        self._draw_room()
        self._draw_colourbar()
        self._draw_strip_frame()
        self._draw_legend()
        self._draw_header()

    # -- fixed parts ---------------------------------------------------

    def _draw_room(self) -> None:
        """The room: field image, equipment, boundaries, the trails, sensors."""
        sc = self.scenario
        ax = _axes(self.fig, ROOM_PX, self.size)
        self.room = ax
        x0, x1 = float(sc.x_faces[0]), float(sc.x_faces[-1])
        y0, y1 = float(sc.y_faces[0]), float(sc.y_faces[-1])
        cmap = matplotlib.colormaps[self.settings.colour_map].copy()
        cmap.set_under("white")
        cmap.set_bad(SOLID_COLOUR)
        self.norm = LogNorm(self.settings.colour_low, self.settings.colour_high)
        self.cmap = cmap
        self.image = ax.imshow(
            self._display(0),
            origin="lower",
            extent=(x0, x1, y0, y1),
            cmap=cmap,
            norm=self.norm,
            interpolation="nearest",
            zorder=1,
        )
        ax.set_xlim(x0, x1)
        ax.set_ylim(y0, y1)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_color(EDGE)
            spine.set_linewidth(1.2)

        renderer = self.fig.canvas.get_renderer()
        px_per_m = ROOM_PX[2] / (x1 - x0)
        for obstacle in sc.config.obstacles:
            label = ax.text(
                0.5 * (obstacle.x_start + obstacle.x_end),
                0.5 * (obstacle.y_start + obstacle.y_end),
                "\n".join(self.settings.labels[obstacle.name].split()),
                ha="center",
                va="center",
                color="white",
                fontsize=SMALL_PT,
                linespacing=1.1,
                zorder=4,
            )
            # A name wider than its block runs up the block instead.
            room = (obstacle.x_end - obstacle.x_start) * px_per_m - 8.0
            if label.get_window_extent(renderer).width > room:
                label.set_text(self.settings.labels[obstacle.name])
                label.set_rotation(90)
        self._draw_boundaries(ax)

        xc = 0.5 * (sc.x_faces[:-1] + sc.x_faces[1:])
        yc = 0.5 * (sc.y_faces[:-1] + sc.y_faces[1:])
        self.xc, self.yc = xc, yc
        # Over the field, under the limit's line (3), the labels and sensors.
        self.trails = LineCollection(
            [], linewidths=TRAIL_WIDTH, capstyle="butt", zorder=2.5
        )
        ax.add_collection(self.trails, autolim=False)

        self.sensors = {}
        for layout in sc.layouts:
            self.sensors[layout.name] = ax.scatter(
                layout.positions[:, 0],
                layout.positions[:, 1],
                s=150,
                marker=MARKERS[layout.name],
                facecolors=OFF_FILL,
                edgecolors=EDGE,
                linewidths=1.8,
                zorder=6,
                clip_on=False,
            )

        self.event_artists = []
        for mark in sc.events:
            if mark.kind == "box":
                artist = Rectangle(
                    (mark.x0, mark.y0),
                    mark.x1 - mark.x0,
                    mark.y1 - mark.y0,
                    fill=False,
                    edgecolor=EVENT_COLOUR,
                    linewidth=2.0,
                    zorder=5,
                )
                ax.add_patch(artist)
                label = ax.text(
                    mark.x1 + 0.08,
                    mark.y1 + 0.08,
                    self.settings.labels[mark.name],
                    fontsize=TEXT_PT,
                    ha="left",
                    va="bottom",
                    zorder=5,
                )
            else:
                artist = Line2D(
                    [mark.x0, mark.x1],
                    [mark.y0, mark.y1],
                    color=EVENT_COLOUR,
                    linewidth=7,
                    solid_capstyle="butt",
                    zorder=5,
                    clip_on=False,
                )
                ax.add_line(artist)
                vertical = mark.x0 == mark.x1
                if vertical:
                    label = ax.text(
                        mark.x0 + 0.1,
                        0.5 * (mark.y0 + mark.y1) + 0.15,
                        self.settings.labels[mark.name],
                        fontsize=TEXT_PT,
                        ha="left",
                        va="bottom",
                        zorder=5,
                    )
                else:
                    label = ax.text(
                        0.5 * (mark.x0 + mark.x1),
                        mark.y0 - 0.1,
                        self.settings.labels[mark.name],
                        fontsize=TEXT_PT,
                        ha="center",
                        va="top",
                        zorder=5,
                    )
            label.set_bbox(
                dict(facecolor="white", alpha=0.75, edgecolor="none", pad=1.5)
            )
            self.event_artists.append((mark, artist, label))

    def _draw_boundaries(self, ax: Axes) -> None:
        """Supply, outlets and door as bars outside the room's edges."""
        sc = self.scenario
        x_hi = float(sc.x_faces[-1])
        y_hi = float(sc.y_faces[-1])
        bar = 0.06
        for name, seg in sc.config.boundaries.items():
            if seg.location not in ("top", "bottom", "left", "right"):
                continue
            if seg.type == "velocity_inlet":
                colour = "#9ecae1"
            elif seg.type in ("fixed_flow_outlet", "pressure_outlet"):
                colour = "#404040"
            elif name == "door":
                colour = "#c9a66b"
            else:
                continue
            if seg.location in ("top", "bottom"):
                a = 0.0 if seg.x_start is None else seg.x_start
                b = x_hi if seg.x_end is None else seg.x_end
                y = y_hi if seg.location == "top" else -bar
                rect = Rectangle((a, y), b - a, bar, color=colour, clip_on=False)
            else:
                a = 0.0 if seg.y_start is None else seg.y_start
                b = y_hi if seg.y_end is None else seg.y_end
                x = -bar if seg.location == "left" else x_hi
                rect = Rectangle((x, a), bar, b - a, color=colour, clip_on=False)
            rect.set_zorder(3)
            ax.add_patch(rect)

    def _draw_colourbar(self) -> None:
        """The scale, in multiples of the limit, with the limit's line."""
        cax = _axes(self.fig, COLOURBAR_PX, self.size)
        bar = self.fig.colorbar(self.image, cax=cax, extend="min")
        low, high = self.settings.colour_low, self.settings.colour_high
        # The decades inside the range; the limit, 1, is always one of them.
        decades = range(
            math.ceil(math.log10(low) - 1.0e-9),
            math.floor(math.log10(high) + 1.0e-9) + 1,
        )
        ticks = [10.0**k for k in decades]
        bar.set_ticks(ticks)
        bar.set_ticklabels(["limit" if k == 0 else f"{10.0**k:g}" for k in decades])
        bar.ax.tick_params(labelsize=SMALL_PT)
        bar.ax.axhline(1.0, color="black", linewidth=2.0)
        bar.ax.minorticks_off()
        self.fig.text(
            (COLOURBAR_PX[0] + COLOURBAR_PX[2] / 2) / self.size[0],
            (COLOURBAR_PX[1] + COLOURBAR_PX[3] + 14) / self.size[1],
            f"{self.settings.channel * 1.0e6:g} micrometres\nand larger,\n"
            "times the limit",
            ha="center",
            va="bottom",
            fontsize=SMALL_PT,
        )

    def _draw_legend(self) -> None:
        """The key to the marks: a sensor lit and dark, the limit, the flow."""
        ax = _axes(self.fig, LEGEND_PX, self.size)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 4)
        ax.axis("off")
        rows = (
            (3.4, "sensor lit"),
            (2.4, "sensor dark"),
            (1.4, "the limit"),
            (0.4, "air flow"),
        )
        for y, text in rows:
            ax.text(0.34, y, text, fontsize=SMALL_PT, ha="left", va="center")
        for y, fill in ((3.4, ON_COLOUR), (2.4, OFF_FILL)):
            for x, marker in ((0.05, "o"), (0.2, "s")):
                ax.scatter(
                    [x],
                    [y],
                    s=110,
                    marker=marker,
                    facecolors=fill,
                    edgecolors=EDGE,
                    linewidths=1.6,
                )
        ax.plot([0.0, 0.26], [1.4, 1.4], color="black", linewidth=1.3)
        # A trail as the room draws one: faint at its tail, strong at its head.
        edges = np.linspace(0.0, 0.26, vf.TRAIL_SEGMENTS + 1)
        weight = np.linspace(vf.TAIL_WEIGHT, 1.0, vf.TRAIL_SEGMENTS)
        key = LineCollection(
            [[(a, 0.4), (b, 0.4)] for a, b in itertools.pairwise(edges)],
            colors=[(*TRACER_DARK, TRACER_DARK_ALPHA * w) for w in weight],
            linewidths=TRAIL_WIDTH * 1.5,
            capstyle="butt",
        )
        ax.add_collection(key)

    def _draw_header(self) -> None:
        """The title, what lights a sensor, the best four's note and the clock."""
        width, height = self.size
        self.fig.text(
            30 / width,
            (height - 14) / height,
            self.entry.title,
            fontsize=TITLE_PT,
            fontweight="bold",
            ha="left",
            va="top",
        )
        self.fig.text(
            NOTE_PX[0] / width,
            NOTE_PX[1] / height,
            SEARCHED_NOTE,
            fontsize=SMALL_PT,
            ha="left",
            va="bottom",
            color="#333333",
        )
        self.fig.text(
            30 / width,
            (height - 50) / height,
            f"A sensor lights at the limit: {self.scenario.limit:,.0f} particles of "
            f"{self.settings.channel * 1.0e6:g} micrometres and larger per cubic metre.",
            fontsize=SMALL_PT,
            ha="left",
            va="top",
            color="#333333",
        )
        self.clock = self.fig.text(
            (width - 30) / width,
            (height - 14) / height,
            "",
            fontsize=TITLE_PT,
            ha="right",
            va="top",
        )
        self.air = self.fig.text(
            (width - 30) / width,
            (height - 50) / height,
            "",
            fontsize=SMALL_PT,
            ha="right",
            va="top",
            color="#333333",
        )

    def _draw_strip_frame(self) -> None:
        """The strip's fixed parts: axes, lanes, the event's span, labels."""
        sc = self.scenario
        ax = _axes(self.fig, STRIP_PX, self.size)
        self.strip = ax
        self.lanes = {}
        top = 0.0
        for layout in sc.layouts:
            rows = []
            for s in range(len(layout.sensors)):
                rows.append(top - s - 1)
            self.lanes[layout.name] = rows
            top -= len(layout.sensors) + 1.2
        bottom = top + 0.2
        ax.set_ylim(bottom, 0.4)
        ax.set_xlim(self.start, self.end)
        ax.set_yticks([])
        for side in ("left", "right", "top"):
            ax.spines[side].set_visible(False)
        ax.tick_params(axis="x", labelsize=SMALL_PT)
        ax.set_xlabel(
            f"seconds, played at {self.entry.speed:g} times real speed",
            fontsize=SMALL_PT,
            loc="right",  # clear of the note at the frame's bottom left
        )
        for rows in self.lanes.values():
            for y in rows:
                ax.plot(
                    [self.start, self.end],
                    [y + 0.4, y + 0.4],
                    color="#d0d0d0",
                    linewidth=0.8,
                    zorder=1,
                )
        for mark in sc.events:
            ax.axvspan(mark.start, mark.end, color=SHADE, zorder=0)
            ax.text(
                mark.start,
                0.35,
                f" {self.settings.labels[mark.name]}",
                fontsize=SMALL_PT,
                ha="left",
                va="top",
                color="#444444",
            )

        lab = _axes(self.fig, LABELS_PX, self.size)
        lab.set_xlim(0, 1)
        lab.set_ylim(bottom, 0.4)
        lab.axis("off")
        self.status = {}
        for layout in sc.layouts:
            rows = self.lanes[layout.name]
            y_mid = 0.5 * (rows[0] + rows[-1]) + 0.4
            lab.scatter(
                [0.03],
                [y_mid + 0.9],
                s=150,
                marker=MARKERS[layout.name],
                facecolors=OFF_FILL,
                edgecolors=EDGE,
                linewidths=1.8,
            )
            lab.text(
                0.08,
                y_mid + 0.9,
                vf.LAYOUT_LABELS[layout.name],
                fontsize=BIG_PT,
                fontweight="bold",
                ha="left",
                va="center",
            )
            self.status[layout.name] = lab.text(
                0.08, y_mid - 0.7, "", fontsize=TEXT_PT, ha="left", va="center"
            )
        self.strip_bars: list = []

    # -- per instant ---------------------------------------------------

    def _display(self, index: int) -> np.ndarray:
        """Frame INDEX's ratio for the image: zeros below the range, SOLID NaN."""
        ratio = self.scenario.ratio[index]
        # LogNorm masks values at or below zero as bad, which would draw clean
        # air in the equipment's grey; anything below the range shows as under.
        return np.maximum(ratio, 0.5 * self.settings.colour_low)

    def _status(self, name: str, index: int) -> str:
        """A layout's status text on frame INDEX."""
        sc = self.scenario
        t = float(sc.times[index])
        on = sc.states[name][index]
        if sc.starts_dirty:
            if on.any():
                return f"{int(on.sum())} of {on.size} sensors lit"
            past = sc.states[name][: index + 1].any(axis=1)
            last_on = np.nonzero(past)[0]
            if last_on.size:
                cleared = float(sc.times[last_on[-1] + 1])
                return f"all dark from {cleared:.0f} s"
            return "all dark"
        first = sc.first_alarm(name)
        onset = sc.onsets[0][1]
        if np.isinf(first):
            return "no sensor lights"
        if t >= onset + first:
            return f"first lit {_seconds(first)} after it began"
        return "none lit yet"

    def _move_air(self, t: float, index: int) -> None:
        """Carry the tracers to T and draw their trails over frame INDEX.

        The first call, or a call earlier than the tracers' time, seeds them
        afresh at T (a still, or a video's first frame); a later call carries
        them on, so a video's tracers move continuously on its clock.
        """
        entry, motion = self.entry, self.settings.motion
        if self.tracers is None or t < self.tracers.time - vf.CLOCK_ATOL:
            self.tracers = vf.Tracers(
                self.scenario,
                speed=entry.speed,
                fps=self.settings.fps,
                count=entry.tracers,
                trail=entry.trail,
                motion=motion,
                start=t,
            )
        else:
            self.tracers.advance(t)
        trails = self.tracers.trails()
        j, i = self.tracers.head_cells()
        ratio = np.nan_to_num(self.scenario.ratio[index][j, i])
        light = (ratio >= motion.white_above)[trails.tracer]
        colours = np.empty((trails.weight.size, 4))
        colours[:, :3] = np.where(light[:, None], TRACER_LIGHT, TRACER_DARK)
        colours[:, 3] = trails.weight * np.where(
            light, TRACER_LIGHT_ALPHA, TRACER_DARK_ALPHA
        )
        self.trails.set_segments(trails.segments)
        self.trails.set_color(colours)

    def draw(self, t: float) -> int:
        """Update the figure to the playback instant T; return the frame shown."""
        sc = self.scenario
        index = vf.frame_index(sc.times, t)
        t_frame = float(sc.times[index])
        self.image.set_data(self._display(index))
        if self._contour is not None:
            self._contour.remove()
        ratio = sc.ratio[index]
        if np.nanmax(ratio) >= 1.0:
            # SOLID cells masked, not zeroed: a zero there would trace the limit
            # along every equipment face the contamination touches.
            self._contour = self.room.contour(
                self.xc,
                self.yc,
                np.ma.masked_invalid(ratio),
                levels=[1.0],
                colors="black",
                linewidths=1.3,
                zorder=3,
            )
        else:
            self._contour = None

        self._move_air(t, index)

        for name, artist in self.sensors.items():
            on = sc.states[name][index]
            artist.set_facecolors([ON_COLOUR if s else OFF_FILL for s in on])

        for mark, artist, label in self.event_artists:
            active = mark.start <= t_frame < mark.end
            artist.set_visible(active)
            label.set_visible(active)

        for bar in self.strip_bars:
            bar.remove()
        self.strip_bars = []
        times = sc.times
        upper = np.append(times[1:], sc.t_final)
        for name, rows in self.lanes.items():
            states = sc.states[name]
            for s, y in enumerate(rows):
                on = np.nonzero(states[: index + 1, s])[0]
                spans = [
                    (float(times[i]), float(min(upper[i], t_frame) - times[i]))
                    for i in on
                ]
                spans = [(a, w) for a, w in spans if w > 0.0]
                if spans:
                    self.strip_bars.append(
                        self.strip.broken_barh(
                            spans, (y, 0.8), facecolors=ON_COLOUR, zorder=2
                        )
                    )
            self.status[name].set_text(self._status(name, index))
        self.strip_bars.append(
            self.strip.axvline(t_frame, color="black", linewidth=1.2, zorder=3)
        )

        self.clock.set_text(f"{t_frame:.2f} seconds")
        share = 100.0 * float(sc.share_above[index])
        self.air.set_text(f"air above the limit: {share:.1f}%")
        return index

    def save(self, path: Path) -> None:
        """Write the figure as a PNG of the video's size."""
        path.parent.mkdir(parents=True, exist_ok=True)
        self.fig.savefig(path, dpi=DPI)

    def rgb(self) -> np.ndarray:
        """The figure as drawn now: [height, width, 3] uint8."""
        self.fig.canvas.draw()
        return np.ascontiguousarray(np.asarray(self.fig.canvas.buffer_rgba())[:, :, :3])

    def close(self) -> None:
        """Release the figure."""
        plt.close(self.fig)


def draw_still(
    settings: vf.Settings, name: str, at: float | None, out_dir: Path
) -> Path:
    """Draw scenario NAME's still at time AT (its settings' still when None)."""
    scenario = vf.load_scenario(settings, name)
    renderer = FrameRenderer(scenario, settings)
    t = settings.scenario(name).still if at is None else at
    renderer.draw(t)
    path = out_dir / f"{name}.png"
    renderer.save(path)
    renderer.close()
    return path


def encode(
    frames: Iterable[np.ndarray], path: Path, size: tuple[int, int], fps: int, crf: int
) -> int:
    """Encode RGB frames as an MP4 every browser plays.

    H.264 (libx264) in yuv420p, with the index at the front (``+faststart``)
    so a page can start playing before the file has loaded. The encoder is
    the ffmpeg that the pinned imageio-ffmpeg wheel carries.

    Parameters
    ----------
    frames : Iterable[np.ndarray]
        [height, width, 3] uint8 each.
    path : Path
        The MP4 to write.
    size : tuple[int, int]
        (width, height) in pixels, both even.
    fps : int
        Frames per second.
    crf : int
        libx264's constant rate factor.

    Returns
    -------
    int
        The number of frames written.
    """
    import imageio_ffmpeg  # the encoder, needed only here

    width, height = size
    if width % 2 or height % 2:
        raise ValueError(f"yuv420p needs even sizes, got {width}x{height}")
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio_ffmpeg.write_frames(
        str(path),
        size,
        fps=fps,
        codec="libx264",
        pix_fmt_in="rgb24",
        pix_fmt_out="yuv420p",
        quality=None,
        macro_block_size=2,
        ffmpeg_log_level="error",
        output_params=["-crf", str(crf), "-preset", "slow", "-movflags", "+faststart"],
    )
    writer.send(None)
    count = 0
    try:
        for frame in frames:
            if frame.shape != (height, width, 3):
                raise ValueError(
                    f"frame {count} is {frame.shape}; the video is {height}x{width}x3"
                )
            writer.send(frame)
            count += 1
    finally:
        writer.close()
    return count


def write_video(settings: vf.Settings, name: str, out_dir: Path) -> tuple[Path, int]:
    """Render scenario NAME's video on the uniform clock; return its path and frames."""
    scenario = vf.load_scenario(settings, name)
    renderer = FrameRenderer(scenario, settings)
    entry = settings.scenario(name)
    clock = vf.playback_times(renderer.start, renderer.end, entry.speed, settings.fps)

    def frames() -> Iterator[np.ndarray]:
        for t in clock:
            renderer.draw(float(t))
            yield renderer.rgb()

    path = out_dir / f"{name}.mp4"
    try:
        count = encode(
            frames(),
            path,
            (settings.width, settings.height),
            settings.fps,
            settings.crf,
        )
    finally:
        renderer.close()
    return path, count


def _without_fields(scenario: vf.ScenarioFrames) -> vf.ScenarioFrames:
    """SCENARIO without its field frames, for readers of the rest alone.

    A clean-out's fields are about a gigabyte, and the table and the
    deposition figure read none of them.
    """
    return replace(scenario, ratio=np.empty((0, 0, 0)))


def draw_deposition(
    scenarios: Sequence[vf.ScenarioFrames], settings: vf.Settings, path: Path
) -> Path:
    """The share of the supplied particles deposited, smallest and largest class.

    One pair of bars per scenario on a logarithmic axis, from the last
    frame's budgets (``ScenarioFrames.deposited``), each pair labelled with
    the larger class's share over the smaller's.
    """
    config = scenarios[0].config
    classes = [vf.class_of(config, d) for d in settings.deposition_sizes]
    labels = [f"{config.particle_sizes[k] * 1e6:g} um" for k in classes]
    colours = (DEPOSITION_COLOURS[0], DEPOSITION_COLOURS[1])
    fig, ax = plt.subplots(figsize=(8.0, 4.5), dpi=150)
    x = np.arange(len(scenarios))
    width = 0.36
    for n, (k, label, colour) in enumerate(zip(classes, labels, colours, strict=True)):
        shares = [sc.deposited[k] for sc in scenarios]
        ax.bar(x + (n - 0.5) * width, shares, width * 0.92, color=colour, label=label)
    for i, sc in enumerate(scenarios):
        small, large = (sc.deposited[k] for k in classes)
        ax.text(
            i,
            large * 1.6,
            f"{large / small:.0f}x",
            ha="center",
            va="bottom",
            fontsize=10,
            color="#191919",
        )
    ax.set_yscale("log")
    ax.set_ylim(1e-6, 1.0)
    ax.set_xticks(x, [sc.name for sc in scenarios])
    ax.set_ylabel("share of supplied particles deposited")
    ax.set_title(
        f"Share deposited by the run's end; above each pair, {labels[1]} over {labels[0]}",
        loc="left",
        fontsize=12,
    )
    ax.legend(frameon=False, loc="upper right", ncols=2)
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors="#666666")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


def table_block(text: str) -> str:
    """The table between its report markers."""
    return f"{TABLE_BEGIN}\n{text}{TABLE_END}"


def check_table(text: str, report: Path) -> bool:
    """Whether REPORT holds TEXT between the table's markers."""
    content = report.read_text(encoding="utf-8")
    if TABLE_BEGIN not in content or TABLE_END not in content:
        raise ValueError(f"{report} holds no {TABLE_BEGIN} ... {TABLE_END} block")
    start = content.index(TABLE_BEGIN)
    stop = content.index(TABLE_END) + len(TABLE_END)
    return content[start:stop] == table_block(text)


def main(argv: list[str] | None = None) -> int:
    """The command line: stills, or the control table with its check."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    stills = sub.add_parser("stills", help="one PNG per scenario")
    stills.add_argument("--scenario", action="append", help="default: all")
    stills.add_argument("--at", type=float, help="seconds; default: the settings'")
    stills.add_argument("--out", type=Path, default=OUT_DIR / "stills")
    videos = sub.add_parser("videos", help="one MP4 per scenario")
    videos.add_argument("--scenario", action="append", help="default: all")
    videos.add_argument("--out", type=Path, default=OUT_DIR / "videos")
    deposition = sub.add_parser("deposition", help="the deposited-share figure")
    deposition.add_argument("--out", type=Path, default=DEPOSITION_PATH)
    table = sub.add_parser("table", help="the control table")
    table.add_argument("--check", type=Path, help="a report holding the table")
    parser.add_argument("--settings", type=Path, default=vf.SETTINGS_PATH)
    args = parser.parse_args(argv)
    settings = vf.load_settings(args.settings)
    names = [entry.name for entry in settings.scenarios]

    if args.command == "stills":
        for name in args.scenario or names:
            print(draw_still(settings, name, args.at, args.out))
        return 0
    if args.command == "videos":
        for name in args.scenario or names:
            path, count = write_video(settings, name, args.out)
            print(f"{path}: {count} frames, {path.stat().st_size} bytes")
        return 0

    scenarios = [_without_fields(vf.load_scenario(settings, name)) for name in names]
    if args.command == "deposition":
        print(draw_deposition(scenarios, settings, args.out))
        return 0
    text = vf.table_text(scenarios, settings)
    if args.check is None:
        print(text, end="")
        return 0
    if check_table(text, args.check):
        print(f"{args.check}: the table matches")
        return 0
    print(f"{args.check}: the table differs; generated:\n{text}", end="")
    return 1


if __name__ == "__main__":
    sys.exit(main())
