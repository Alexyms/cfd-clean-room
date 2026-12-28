"""The decision page in Microsoft Edge: its screenshots, its folds and its width (prompt 123).

    python docs/reports/probe123/shots123.py          # pictures and page_layout.json
    python docs/reports/probe123/shots123.py --only 390x844 dark

Edge runs from the command line, headless, on a file path, with no debugging
port: ``--screenshot`` for the pictures and ``--dump-dom`` for the layout. The
page is copied to a temporary folder with one script added at its end, which
writes where things lie once the page says it is ready: nothing in the page
that ships is made for this. The page data are the local
``site/decision_tools/data/records.js`` (``scripts/page_data.py``).

A headless window is never narrower than about 500 pixels, so the phone's
width is a frame of 390 by 844 in a wider window: the page inside reads its
frame's width, as it would a phone's.
"""

import argparse
import html
import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PAGE = ROOT / "site" / "decision_tools"
EDGE = Path("C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe")
OUT = HERE / "page_layout.json"
SIZES = {"1280x900": (1280, 900), "390x844": (390, 844)}
SCHEMES = ("light", "dark")
# What the page measures of itself: the window, how wide the document is, every
# element that ends past the window's right edge, and where the parts lie.
MEASURE = """
<script>
(function () {
  const ids = ["answer-placement", "answer-coverage", "map-placement", "use-configured",
    "count", "strip", "short-limits", "answer-backtrack", "map-backtrack", "answer-clean",
    "map-clean", "settings", "scope", "technical"];
  const done = () => {
    if (document.body.dataset.ready !== "true") return setTimeout(done, 50);
    const wide = document.documentElement.clientWidth;
    const over = [...document.querySelectorAll("body *")]
      .filter((e) => e.getClientRects().length && e.getBoundingClientRect().right > wide + 0.5)
      .map((e) => e.id || e.tagName);
    const small = [...document.querySelectorAll("button, input, summary, a, .modes label")]
      .filter((e) => e.getClientRects().length && e.getBoundingClientRect().height < 27.5)
      .map((e) => `${e.id || e.textContent.trim() || e.tagName} ${e.getBoundingClientRect().height}`);
    const at = {};
    for (const id of ids) {
      const box = document.getElementById(id).getBoundingClientRect();
      at[id] = [Math.round(box.top + scrollY), Math.round(box.bottom + scrollY)];
    }
    const result = { window: [innerWidth, innerHeight], dark: matchMedia("(prefers-color-scheme: dark)").matches,
      scrollWidth: document.documentElement.scrollWidth, clientWidth: wide, over, small, at };
    const text = JSON.stringify(result);
    document.body.dataset.layout = text;
    if (parent !== window) parent.postMessage(text, "*");
  };
  done();
})();
</script>
"""
FRAME = """<!DOCTYPE html><html><head><style>body {{ margin: 0; }}
iframe {{ border: 0; width: {width}px; height: {height}px; display: block; }}</style></head>
<body><iframe src="index.html"></iframe>
<script>addEventListener("message", (e) => {{ document.body.dataset.layout = e.data; }});</script>
</body></html>
"""


def edge(profile: Path, size: tuple[int, int], dark: bool, *arguments: str) -> str:
    """Run Edge headless on the arguments; what it printed."""
    done = subprocess.run(
        [
            str(EDGE),
            "--headless",
            "--disable-gpu",
            "--no-first-run",
            "--hide-scrollbars",
            f"--user-data-dir={profile}",
            f"--window-size={size[0]},{size[1]}",
            f"--blink-settings=preferredColorScheme={0 if dark else 1}",
            "--virtual-time-budget=20000",
            *arguments,
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=120,
        check=False,
    )
    return done.stdout


def shoot(folder: Path, name: str, scheme: str) -> dict:
    """One size and scheme: the picture written, the layout returned."""
    width, height = SIZES[name]
    narrow = width < 500
    entry, size = "index.html", (width, height)
    if narrow:
        entry, size = "frame.html", (600, height)
        (folder / entry).write_text(
            FRAME.format(width=width, height=height), encoding="utf-8"
        )
    url = (folder / entry).as_uri()
    picture = HERE / f"page_{name}_{scheme}.png"
    profile = folder / "profile"
    edge(profile, size, scheme == "dark", f"--screenshot={picture}", url)
    if narrow:
        from PIL import Image

        with Image.open(picture) as whole:
            whole.crop((0, 0, width, height)).save(picture)
    # Without a picture the window is smaller than asked by its own frame.
    size = (size[0] + 40, size[1] + 100)
    dom = edge(profile, size, scheme == "dark", "--dump-dom", url)
    found = re.search(r'<body[^>]*data-layout="([^"]*)"', dom)
    if not found:
        raise SystemExit(f"{name} {scheme}: the page never measured itself")
    layout = json.loads(html.unescape(found.group(1)))
    if layout["window"] != [width, height] or layout["dark"] != (scheme == "dark"):
        raise SystemExit(f"{name} {scheme}: measured {layout['window']} instead")
    return layout


def main() -> int:
    """Take the four pictures and write the layouts."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--only", nargs=2, metavar=("SIZE", "SCHEME"))
    parser.add_argument("--full", type=int, help="a picture this many pixels tall")
    options = parser.parse_args()
    wanted = [(n, s) for n in SIZES for s in SCHEMES]
    if options.only:
        wanted = [tuple(options.only)]
    layouts = {}
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as scratch:
        folder = Path(scratch) / "page"
        shutil.copytree(
            PAGE, folder, ignore=shutil.ignore_patterns("room_*", "*.sha256")
        )
        index = folder / "index.html"
        text = index.read_text(encoding="utf-8")
        index.write_text(text.replace("</body>", MEASURE + "</body>"), encoding="utf-8")
        if options.full:
            for name, (width, _) in list(SIZES.items()):
                SIZES[name] = (width, options.full)
        for name, scheme in wanted:
            layouts[f"{name} {scheme}"] = shoot(folder, name, scheme)
    if not options.only and not options.full:
        OUT.write_text(json.dumps(layouts, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(layouts, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
