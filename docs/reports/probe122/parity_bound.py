"""Prompt 122, preamble c: the chained parity test's largest difference per field, in level one.

    python docs/reports/probe122/parity_bound.py OUT.json   # under WSL2, the compiled core installed

Runs ``tests/test_core_flow.py``'s
``test_outer_iterations_are_within_level_one_as_the_reference_runs`` cases and
prints, per case and field, max|core - reference| / (LEVEL_ONE * max|reference|),
the quantity the test bounds by 1 (u, v, p) or 2 (k, eps, nu_t). It was run
under three arithmetics at this round's head and once on 3c039f6's tree with its
own CPU core (``results/builder122/wsl/parity_*.sh``, local); the four outputs
are joined in ``records/parity_bound.json``.
"""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from tests import test_core_flow as t  # noqa: E402

out = {}
cases = [(n, m) for n, m in t.OUTER_CASES if n not in ("320x120", t.SMALL)]
for name, mode in cases:
    ref, core = t._pair_of_solves(name, mode, 3, dots=False)
    row = {}
    for field in t.FIELDS:
        expected = getattr(ref.flow_state, field)
        if expected is None:
            continue
        got = getattr(core.flow_state, field)
        scale = float(np.max(np.abs(expected)))
        worst = float(np.max(np.abs(got - expected)))
        row[field] = worst / (t.LEVEL_ONE * scale) if scale else 0.0
    out[f"{name}/{mode}"] = row
    print(name, mode, {k: round(v, 4) for k, v in row.items()}, flush=True)
Path(sys.argv[1]).write_text(json.dumps(out, indent=1), encoding="utf-8")
