"""Prompt 120's tables, generated from the records (audit round 1, correctness).

Run from the repository root with the project's interpreter:

    python docs/reports/probe120/tables120.py            # writes tables120.md
    python docs/reports/probe120/tables120.py --check    # exit 1 if it is stale

It reads the product's release records (``results/decision/release_records.h5``,
local) and prompt 108's runs of record (``results/builder108/runs/``, local),
and writes ``docs/reports/probe120/tables120.md`` beside this script. Main's
decision reference is loaded from git at ``f2849fb`` (``git show``), so each
finding's reproduction on main and the branch's answer are computed side by
side from the same records. Nothing here is a solver: every number is a
function of the records and the code named in its table. The candidate rules
are the four prompt 120 made: a rule added since is left out, so the tables
stay that round's.
"""

import itertools
import math
import subprocess
import sys
import types
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import page_data  # noqa: E402 -- follows sys.path.insert

from src import decision_reference as dr  # noqa: E402 -- follows sys.path.insert
from src import release_batch as rb  # noqa: E402 -- follows sys.path.insert
from src.config import SimConfig  # noqa: E402 -- follows sys.path.insert
from src.io_manager import RunFile  # noqa: E402 -- follows sys.path.insert
from src.mesh import Mesh  # noqa: E402 -- follows sys.path.insert
from src.solver_transport import (  # noqa: E402 -- follows sys.path.insert
    leftover_account,
)

MAIN = "f2849fb"
RECORDS = ROOT / "results" / "decision" / "release_records.h5"
RUNS = ROOT / "results" / "builder108" / "runs"
PAGE = ROOT / "configs" / "decision" / "page.yaml"
BATCH = ROOT / "configs" / "decision" / "release_batch.yaml"
OUT = Path(__file__).with_name("tables120.md")
# The geometric candidate rules of prompt 120; later rounds added others.
RULES_THEN = (dr.ON_FLOOR_RETURNS, dr.ON_DOOR_LEAVES, dr.IN_NARROW_GAPS)


def main_reference() -> types.ModuleType:
    """Main's ``src/decision_reference.py``, read from git and loaded as a module."""
    text = subprocess.run(
        ["git", "show", f"{MAIN}:src/decision_reference.py"],
        capture_output=True,
        text=True,
        check=True,
        cwd=ROOT,
    ).stdout
    module = types.ModuleType("main_reference")
    sys.modules["main_reference"] = module
    exec(compile(text, "main_reference", "exec"), module.__dict__)
    return module


def table(header: list[str], rows: list[list[object]]) -> str:
    """A Markdown table."""
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines) + "\n"


def pct(share: float) -> str:
    return f"{100.0 * share:.1f}%"


def seconds(value: float) -> str:
    return "inf" if not math.isfinite(value) else f"{value:.2f}"


class Room:
    """The product's records, its configuration and both references' candidate rules."""

    def __init__(self) -> None:
        self.main = main_reference()
        self.records = dr.read_records(RECORDS)
        self.old = self.main.read_records(RECORDS)
        spec = page_data.load_page_spec(PAGE)
        self.rules = spec.rules
        self.config = rb.room_config(rb.load_spec(BATCH))
        self.mesh = Mesh(self.config)
        with h5py.File(RECORDS, "r") as handle:
            self.cells = handle["point_cell"][()]
        self.stand = rb.stand_only(self.config, self.mesh, self.cells)
        found = rb.candidate_exclusions(
            self.config,
            self.mesh,
            self.cells,
            self.rules.door_segments,
            self.rules.narrowest,
            self.rules.door_clearance,
        )
        self.excluded = {name: found[name] for name in RULES_THEN}
        self.new = dr.with_candidate_rule(self.records, self.excluded, PAGE)
        self.old_ruled = self.main.with_candidate_rule(self.old, self.stand, MAIN_PAGE)
        self.configured = np.nonzero(self.records.point_configured)[0].tolist()
        self.floor = self.records.default_floor


MAIN_PAGE = ROOT / "results" / "builder120" / "main_page.yaml"


def write_main_page() -> None:
    """Main's page configuration, read from git, for main's candidate rule."""
    MAIN_PAGE.parent.mkdir(parents=True, exist_ok=True)
    MAIN_PAGE.write_text(
        subprocess.run(
            ["git", "show", f"{MAIN}:configs/decision/page.yaml"],
            capture_output=True,
            text=True,
            check=True,
            cwd=ROOT,
        ).stdout,
        encoding="utf-8",
    )


def backtracking(room: Room) -> str:
    """T1: AUD-01 on main's backtracking and the branch's, the page's demonstration at size 1."""
    rows = []
    for label, layout in (
        ("Configured four", room.configured),
        (
            "Best four (main's rule)",
            list(room.main.greedy(room.old_ruled, 4, room.floor, 1.0).sensors),
        ),
    ):
        pick = min(
            dr.ladder_sizes(room.records, room.floor, room.records.size_range),
            key=lambda pair: (abs(math.log(pair[1])), pair[1]),
        )
        k = pick[0]
        acausal = detectable = single = single_eliminating = branch_acausal = 0
        for s in range(room.records.first_reach.shape[0]):
            delays = room.records.first_reach[s, layout, k]
            seen = {
                p: float(d)
                for p, d in zip(layout, delays, strict=True)
                if math.isfinite(d)
            }
            if not seen:
                continue
            detectable += 1
            first = min(seen.values())
            old = room.main.backtrack(
                room.old,
                layout,
                seen,
                room.floor,
                room.records.size_range,
                room.records.tolerance,
            )
            fits = np.isfinite(old.release_time) & old.consistent
            acausal += int((old.release_time[fits] > first + 1e-12).any())
            if len(seen) == 1:
                single += 1
                heard = room.main.backtrack(
                    room.old,
                    sorted(seen),
                    seen,
                    room.floor,
                    room.records.size_range,
                    room.records.tolerance,
                )
                single_eliminating += int((heard.consistent & ~old.consistent).any())
            new = dr.backtrack(
                room.records,
                layout,
                seen,
                room.floor,
                room.records.size_range,
                room.records.tolerance,
                float(room.records.run_end[s]) - first,
            )
            ok = new.consistent
            branch_acausal += int((new.release_time[ok] > first + 1e-12).any())
        rows.append(
            [label, detectable, acausal, single, single_eliminating, branch_acausal]
        )
    return table(
        [
            "Layout",
            "Detectable spots",
            "Main: some fit after the first detection",
            "Single-sensor detections",
            "Main: silent sensors rule out any spot",
            "Branch: some fit after the first detection",
        ],
        rows,
    )


def off_ladder(room: Room) -> str:
    """T2: releases midway between ladder sizes, traced on the ladder (AUD-23)."""
    sizes = dr.ladder_sizes(room.records, room.floor, room.records.size_range)
    rows = []
    layouts = (
        ("configured four", room.configured),
        ("best four", list(dr.greedy(room.new, 4, room.floor, 1.0).sensors)),
    )
    for (label, layout), tolerance in (
        (pair, t) for pair in layouts for t in (5.0, 10.0, room.records.tolerance)
    ):
        lost = traced = 0
        for (_, low), (_, high) in itertools.pairwise(sizes):
            if low < 0.3 or high > 3.0:
                continue
            size = math.sqrt(low * high)
            delays = dr.reach_times(room.records, room.floor / size, layout)
            for s in range(delays.shape[0]):
                seen = {
                    p: float(d)
                    for p, d in zip(layout, delays[s], strict=True)
                    if math.isfinite(d)
                }
                if not seen:
                    continue
                traced += 1
                got = dr.backtrack(
                    room.records,
                    layout,
                    seen,
                    room.floor,
                    room.records.size_range,
                    tolerance,
                    float(room.records.run_end[s]) - min(seen.values()),
                )
                lost += int(not got.consistent[s])
        rows.append(
            [
                label,
                f"{tolerance:g}",
                traced,
                lost,
                pct(lost / traced) if traced else "-",
            ]
        )
    return table(
        [
            "Layout",
            "Tolerance (s)",
            "Releases traced",
            "True spot not among the fits",
            "Share",
        ],
        rows,
    )


def clean(room: Room) -> str:
    """T3: AUD-02, the clean time's median on main's and the branch's definitions."""
    rows = []
    for size in (0.1, 1.0, 100.0):
        old = room.main.clean_times(room.old, size)
        new = dr.clean_times(room.records, size)
        ordered = np.sort(old)
        lower = float(ordered[(ordered.size - 1) // 2])
        rows.append(
            [
                f"{size:g}",
                old.size,
                seconds(lower),
                seconds(float(np.median(old))),
                seconds(dr.median(new)),
                seconds(float(np.percentile(new, 90)))
                if np.isfinite(np.percentile(new, 90))
                else "inf",
                int(np.isinf(new).sum()),
            ]
        )
    return table(
        [
            "Size (units)",
            "Spots",
            "Main: page's median (lower middle), last frame dirty",
            "Main's clean time, true median",
            "Branch: median, first frame clean",
            "Branch: 90th percentile",
            "Branch: not shown clean",
        ],
        rows,
    )


def candidates(room: Room) -> str:
    """T4: AUD-09, what each candidate rule leaves out and the best four under each rule set."""
    masks = dr.left_out(
        room.records.point_centre,
        room.records.point_configured,
        room.excluded,
        room.rules.lowest,
    )
    rows = [[name, int(mask.sum())] for name, mask in masks.items()]
    rows.append(["any rule", int(np.logical_or.reduce(list(masks.values())).sum())])
    rows.append(["usable (branch)", int(room.new.point_usable.sum())])
    rows.append(["usable (main)", int(room.old_ruled.point_usable.sum())])
    return table(["Rule", "Candidate points left out"], rows)


def candidates_on_main(room: Room) -> str:
    """T4b: AUD-09 reproduced on main's rule: what its usable candidates hold."""
    usable = np.nonzero(room.old_ruled.point_usable)[0]
    c = room.records.point_centre[usable]
    stand = room.stand[usable]
    door = room.config.boundaries["door"]
    rows = [
        ["usable candidates", usable.size],
        [
            "below 0.5 m on a wall, the ceiling or furniture",
            int(((c[:, 1] < 0.5) & ~stand).sum()),
        ],
        ["lowest of them, m", f"{c[(c[:, 1] < 0.5) & ~stand, 1].min():.4f}"],
        [
            "within the standoff of the door's leaf",
            int(
                (
                    (c[:, 0] <= room.config.placement.standoff)
                    & (c[:, 1] <= door.y_end)
                ).sum()
            ),
        ],
        [
            "in the slot behind the hood bench (x > 7.6 m, y < 0.9 m)",
            int(((c[:, 0] > 7.6) & (c[:, 1] < 0.9)).sum()),
        ],
    ]
    best = room.main.greedy(room.old_ruled, 4, room.floor, 1.0)
    spans = [
        (name, b.x_start, b.x_end)
        for name, b in room.config.boundaries.items()
        if b.location == "bottom" and b.type != "wall"
    ]
    for p in best.sensors:
        x, y = room.records.point_centre[p]
        over = [name for name, a, b in spans if a <= x <= b]
        rows.append(
            [
                f"best four's point {p}",
                f"({x:.4f}, {y:.4f}), {'a stand' if room.stand[p] else 'a surface'}"
                f"{', over ' + over[0] if over else ''}",
            ]
        )
    return table(["On main's rule", "Count or where"], rows)


def headline(room: Room) -> str:
    """T5: item 1e's interim numbers, not published (prompt 122 restates them on 121's records)."""
    rows = []
    configured = dr.coverage(room.records, room.configured, room.floor, 1.0)
    for label, ruled, ref in (
        ("main's rule (stands below 0.5 m out)", room.old_ruled, room.main),
        ("prompt 120's four rules", room.new, dr),
    ):
        best = ref.greedy(ruled, 4, room.floor, 1.0)
        positions = "; ".join(
            f"({room.records.point_centre[p, 0]:.3f}, {room.records.point_centre[p, 1]:.3f})"
            for p in best.sensors
        )
        rows.append([label, pct(best.shares[-1]), pct(configured.share), positions])
    return table(
        ["Candidates", "Best four", "Configured four", "Best four's points (x, y), m"],
        rows,
    )


def headline_clean(room: Room) -> str:
    """T6: item 1e's interim clean time at one unit, the median and the tail."""
    new = dr.clean_times(room.records, 1.0)
    finite = new[np.isfinite(new)]
    return table(
        [
            "Size (units)",
            "Median",
            "90th percentile",
            "95th percentile",
            "Longest shown",
            "Not shown clean",
        ],
        [
            [
                "1",
                seconds(dr.median(new)),
                seconds(float(np.percentile(new, 90))),
                seconds(float(np.percentile(new, 95))),
                seconds(float(finite.max())),
                f"{int(np.isinf(new).sum())} of {new.size}",
            ]
        ],
    )


def regions(room: Room) -> str:
    """T7: the stop condition's count, usable candidates per region (prompt 120)."""
    spec = page_data.load_page_spec(PAGE)
    usable = np.nonzero(room.new.point_usable)[0]
    c = room.records.point_centre[usable]
    rows = []
    for region in page_data.regions(room.config, spec):
        x0, x1, y0, y1 = region["box"]
        inside = (c[:, 0] >= x0) & (c[:, 0] <= x1) & (c[:, 1] >= y0) & (c[:, 1] <= y1)
        rows.append([f"page region: {region['name']}", int(inside.sum())])
    for x0 in (0.0, 2.0, 4.0, 6.0):
        for y0 in (0.0, 1.5):
            inside = (
                (c[:, 0] >= x0)
                & (c[:, 0] < x0 + 2.0)
                & (c[:, 1] >= y0)
                & (c[:, 1] < y0 + 1.5)
            )
            rows.append(
                [
                    f"tile x {x0:g}-{x0 + 2:g} m, y {y0:g}-{y0 + 1.5:g} m",
                    int(inside.sum()),
                ]
            )
    return table(["Region", "Usable candidates"], rows)


# The product room's own limit, for a run whose file names its base and not the value.
BASE_LIMIT = SimConfig(
    ROOT / "configs" / "clean_room_default.yaml"
).transport.conservation_limit


def leftovers() -> str:
    """T8: AUD-06 on prompt 108's runs of record, every class, against the breach limit."""
    rows = []
    worst = 0.0
    apart = 0
    ratio = 1.0
    for path in sorted(RUNS.glob("*/*.h5")):
        run = RunFile(path)
        mapping = run.read_config().mapping
        limit = float(
            mapping.get("transport", {}).get("conservation_limit", BASE_LIMIT)
        )
        frames = run.read_frame_budgets()
        for k in range(len(frames[0])):
            try:
                account = leftover_account([frame[k] for frame in frames])
            except ValueError:
                continue
            worst = max(worst, account.absolute / limit)
            if account.absolute > 1.001 * abs(account.signed):
                apart += 1
                if account.signed != 0.0:
                    ratio = max(ratio, account.absolute / abs(account.signed))
            rows.append(
                [
                    f"{path.parent.name}/{path.stem}",
                    k,
                    f"{account.closure:.2e}",
                    f"{account.signed:.2e}",
                    f"{account.absolute:.2e}",
                    f"{limit:g}",
                    f"{account.absolute / limit:.3f}",
                ]
            )
    text = table(
        [
            "Run",
            "Class",
            "Booking closure",
            "Leftover, signed",
            "Leftover, running absolute sum (frames)",
            "Breach limit",
            "Absolute / limit",
        ],
        rows,
    )
    return text + (
        f"\nThe largest absolute sum over the limit: {worst:.3f}. In {apart} of the "
        f"{len(rows)} rows the running absolute sum exceeds the signed leftover's magnitude "
        f"by more than 0.1%, by at most {ratio:.1f} times.\n"
    )


def main(argv: list[str]) -> int:
    """Write the tables, or with ``--check`` compare them; the exit status."""
    write_main_page()
    room = Room()
    parts = [
        "<!-- GENERATED by docs/reports/probe120/tables120.py from the records. Do not edit. -->\n",
        "# Prompt 120's tables\n",
        "\n## T1. Backtracking on main and on the branch (AUD-01)\n\n"
        "The page's demonstration: each spot's release at the ladder size nearest one unit, at "
        "the default floor and tolerance, traced with every sensor of the layout; the branch "
        "watches each to its run's end.\n\n",
        backtracking(room),
        "\n## T2. Releases off the ladder (AUD-23)\n\n"
        "Releases midway in the logarithm between two ladder sizes from 0.3 to 3 units, traced "
        "on the ladder by the branch's backtracking, each watched to its run's end; the best "
        "four are prompt 120's.\n\n",
        off_ladder(room),
        "\n## T3. The clean time's median (AUD-02)\n\n",
        clean(room),
        "\n## T4. The candidate rules (AUD-09)\n\n",
        candidates(room),
        "\n## T4b. AUD-09 reproduced on main's rule\n\n",
        candidates_on_main(room),
        "\n## T5. Interim: best four against configured four, one unit, default floor (item 1e)\n\n"
        "Interim, not published: prompt 122 restates the headline on prompt 121's records.\n\n",
        headline(room),
        "\n## T6. Interim: the clean time at one unit (item 1e)\n\n",
        headline_clean(room),
        "\n## T7. Usable candidates per region (the stop condition)\n\n",
        regions(room),
        "\n## T8. The leftover on the runs of record (AUD-06)\n\n"
        "Prompt 108's runs of record, every class supplied; the running absolute sum is read "
        "from the stored frames, a lower bound on the steps' own.\n\n",
        leftovers(),
    ]
    text = "".join(parts)
    if "--check" in argv:
        stale = OUT.read_text(encoding="utf-8") != text
        print(f"{OUT.name} is {'stale' if stale else 'current'}")
        return int(stale)
    OUT.write_text(text, encoding="utf-8", newline="\n")
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
