"""Prompt 106's shared runs: prompt 105b's measure (``share105.py``) with this pass's records.

    python docs/reports/probe106/share106.py run --tag TAG --tree DIR --build DIR
        [--n 3] [--reps 6] [--min-seconds 300] -- COMMAND ...

Run under WSL2. The same measure as test 105's S6 and 105b's T13: ``--n``
processes at once, each repeating COMMAND for ``--min-seconds``, ``--reps``
times; before each repetition the processes on the device, after it the
``nvlddmkm`` events of the Windows System log in the repetition's window and the
count of CUDA's error 719 in the processes' output. The records go to
``results/builder106/share.jsonl`` and the logs to ``results/builder106/share/``.
This pass runs it with the driver's debugger interface enabled (Alex,
2026-12-04), on the turbulence module, three at once, for 30 minutes.
"""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "probe105"))

import share105  # noqa: E402 -- follows sys.path.insert

share105.OUT = share105.REPO / "results" / "builder106"

if __name__ == "__main__":
    share105.main()
