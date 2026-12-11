"""Show that ``tables110.py --check`` fails on the two plants of prompt 110.

Usage, under WSL2 from the repository root (``results/builder110/py.sh``):

    python docs/reports/probe110/plants110.py

Three checks, each ``tables110.py --check`` in its own process:

- the baseline: the run files and settings as they are, which must pass;
- a sensor moved by ten cells: a copy of ``configs/display/visualize.yaml`` with
  the searched layout's litho_east sensor ten cells (0.25 m) to the right, which
  must fail;
- one run's file handed in under another's name: a directory of links to the
  nine runs in which ``dust_x210_y200.h5`` is the release at 1.6 m, which must
  fail.

The plants are made outside the tracked tree (``results/builder110/plants/``
and ``~/scratch110/plants/``); nothing tracked is changed. The outcome goes to
``results/builder110/plants/plants.txt``.
"""

import subprocess
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))

import configs110  # noqa: E402 -- follows sys.path.insert

SETTINGS = ROOT / "configs" / "display" / "visualize.yaml"
RUNS = ROOT / "results" / "builder110" / "runs"
OUT = ROOT / "results" / "builder110" / "plants"
LINKS = Path.home() / "scratch110" / "plants"
TABLES = HERE / "tables110.py"
MOVED_SENSOR = "litho_east"
CELLS_MOVED = 10
DX = 8.0 / 320  # the product grid's cell width, metres
SWAPPED, SWAPPED_FROM = "dust_x210_y200", "dust_x160_y200"


def check(*extra: str) -> tuple[int, str]:
    """``tables110.py --check`` with EXTRA arguments: its exit and its last lines."""
    done = subprocess.run(
        [sys.executable, "-u", str(TABLES), "--check", *extra],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    tail = (done.stdout + done.stderr).strip().splitlines()[-6:]
    return done.returncode, "\n".join(tail)


def moved_settings() -> Path:
    """A copy of the settings with one searched sensor moved ten cells right."""
    mapping = yaml.safe_load(SETTINGS.read_text(encoding="utf-8"))
    for sensor in mapping["searched_layout"]["sensors"]:
        if sensor["name"] == MOVED_SENSOR:
            sensor["x"] = round(sensor["x"] + CELLS_MOVED * DX, 6)
    path = OUT / "visualize_moved.yaml"
    path.write_text(yaml.safe_dump(mapping, sort_keys=False), encoding="utf-8")
    return path


def swapped_runs() -> Path:
    """Links to the nine runs, one name pointing at another position's file."""
    LINKS.mkdir(parents=True, exist_ok=True)
    for name in configs110.names():
        link = LINKS / f"{name}.h5"
        if link.is_symlink() or link.exists():
            link.unlink()
        target = RUNS / f"{SWAPPED_FROM if name == SWAPPED else name}.h5"
        link.symlink_to(target)
    return LINKS


def main() -> int:
    """Run the baseline and the two plants; return 0 when each behaves as it must."""
    OUT.mkdir(parents=True, exist_ok=True)
    cases = (
        ("baseline", (), 0),
        ("a sensor moved by ten cells", ("--settings", str(moved_settings())), 1),
        ("a run file under another's name", ("--runs", str(swapped_runs())), 1),
    )
    lines = []
    ok = True
    for title, extra, want_fail in cases:
        status, tail = check(*extra)
        caught = (status != 0) if want_fail else (status == 0)
        ok &= caught
        verdict = ("caught" if want_fail else "passes") if caught else "NOT AS REQUIRED"
        lines.append(f"## {title}: exit {status}, {verdict}\n\n{tail}\n")
        print(lines[-1], flush=True)
    (OUT / "plants.txt").write_text("\n".join(lines), encoding="utf-8")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
