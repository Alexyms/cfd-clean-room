"""The audit rounds' committed records equal what their scripts give (prompt 122, preamble d).

``docs/reports/probe121/records/cfl.json`` is written by
``docs/reports/probe121/cfl121.py`` from prompt 121's three dust runs at CFL
0.4, 0.2 and 0.1. Its room block was copied in by hand in that round; since
prompt 122 the script writes it, and this test runs the script's check on the
runs. The runs are local (``results/`` is not committed), so the test runs on
the machine of record and skips elsewhere; ``CFD_CFL_RUNS`` names another
folder holding them.
"""

import importlib.util
import json
import os
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "docs" / "reports" / "probe121" / "cfl121.py"
RUNS = Path(os.environ.get("CFD_CFL_RUNS", ROOT / "results" / "builder121" / "runs"))


def _script():
    spec = importlib.util.spec_from_file_location("cfl121", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _have_runs() -> bool:
    return all((RUNS / name).exists() for name in _script().RUNS.values())


needs_runs = pytest.mark.skipif(
    not SCRIPT.exists() or not _have_runs(),
    reason=f"prompt 121's CFL runs are not in {RUNS} (machine of record only)",
)


@pytest.mark.integration
@needs_runs
class TestTheCflRecord:
    """cfl.json, room block included, is cfl121.py's output on the runs."""

    def test_the_committed_record_is_the_scripts_output(self) -> None:
        """The script's check passes on the committed record."""
        assert _script().main([str(RUNS), "--check"]) == 0

    def test_a_hand_edit_of_the_room_block_is_caught(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A room value changed in a copy of the record fails the check."""
        module = _script()
        record = json.loads(module.OUT.read_text(encoding="utf-8"))
        record["0.1"]["room"]["room_clean_05um"] += 0.1
        planted = tmp_path / "cfl.json"
        planted.write_text(json.dumps(record, indent=1), encoding="utf-8")
        monkeypatch.setattr(module, "OUT", planted)
        assert module.main([str(RUNS), "--check"]) == 1
