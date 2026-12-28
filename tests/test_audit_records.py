"""The audit rounds' committed records equal what their scripts give (prompt 122, preamble d).

``docs/reports/probe121/records/cfl.json`` is written by
``docs/reports/probe121/cfl121.py`` from prompt 121's three dust runs at CFL
0.4, 0.2 and 0.1. Its room block was copied in by hand in that round; since
prompt 122 the script writes it, and this test runs the script's check on the
runs. The runs are local (``results/`` is not committed), so the test runs on
the machine of record and skips elsewhere; ``CFD_CFL_RUNS`` names another
folder holding them.

Prompt 122's own records (``docs/reports/probe122/records/``) are made by its
scripts from the batch file, its logs and the time-step study's runs, all
local, and its tables (``tables122.md``) from those records alone: the tables'
check runs everywhere, CI included; each record's check runs where its inputs
are (``CFD_RECORDS_122``, ``CFD_RUNS_122`` and ``CFD_CFL_SPOT_122`` name them).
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


PROBE = ROOT / "docs" / "reports" / "probe122"
RECORDS_122 = Path(
    os.environ.get(
        "CFD_RECORDS_122", ROOT / "results" / "decision" / "release_records_122.h5"
    )
)
RUNS_122 = Path(
    os.environ.get("CFD_RUNS_122", ROOT / "results" / "builder122" / "runs")
)


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, PROBE / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.integration
class TestTheRound3Tables:
    """tables122.md is tables122.py's output on the committed records, everywhere."""

    def test_the_tables_are_current(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr("sys.argv", ["tables122.py", "--check"])
        assert _load("tables122").main() == 0

    def test_a_record_changed_by_hand_is_caught(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The cross-validated share moved in a copy of the record: the tables are stale."""
        module = _load("tables122")
        folder = tmp_path / "records"
        folder.mkdir()
        for path in module.RECORDS.glob("*.json"):
            (folder / path.name).write_bytes(path.read_bytes())
        record = json.loads((folder / "headline_new.json").read_text(encoding="utf-8"))
        record["cross_validation"]["best_mean"] += 0.001
        (folder / "headline_new.json").write_text(json.dumps(record), encoding="utf-8")
        monkeypatch.setattr(module, "RECORDS", folder)
        monkeypatch.setattr("sys.argv", ["tables122.py", "--check"])
        assert module.main() == 1


@pytest.mark.unit
class TestTheTimeStepSpread:
    """P8 scores every point with a positive peak, as committed before the runs.

    The rule is ``85b9024``'s; the split into detecting sensors and quiet
    points is reported beside it and does not change the score. Each test names
    the plant that makes it fail.
    """

    @staticmethod
    def _record() -> dict:
        def point(reach: float | None, peak: float, time: float) -> dict:
            levels = {"10": reach, "1": reach, "0.1": reach}
            return {"first_reach": levels, "peak": peak, "peak_time": time}

        runs = {}
        for cfl, frame in (("0.4", 0.36), ("0.2", 0.18), ("0.1", 0.09)):
            runs[cfl] = {
                "frame_interval": frame,
                "points": {
                    "seen": point(1.0, 1.0e4, 30.0),
                    "quiet": point(None, 1.0e-100, 50.0),
                    "dark": point(None, 0.0, 0.0),
                },
                "room_clean": {"1": 90.0},
            }
        return {"runs": runs}

    def test_a_quiet_points_peak_time_counts_in_the_score(self) -> None:
        """Fails if the score reads the detecting sensors alone (1033f15's rule)."""
        record = self._record()
        record["runs"]["0.1"]["points"]["quiet"]["peak_time"] = 51.0
        spread = _load("tables122").cfl_spread(record)
        assert spread["peak_time"] == pytest.approx(1.0)
        assert spread["peak_time_quiet"] == pytest.approx(1.0)
        assert spread["peak_time_detecting"] == 0.0
        assert spread["peak_quiet"] == pytest.approx(1.0e-100)

    def test_a_detecting_sensors_peak_time_counts(self) -> None:
        """Fails if the detecting sensors are left out of the score or of their own spread."""
        record = self._record()
        record["runs"]["0.1"]["points"]["seen"]["peak_time"] = 31.0
        spread = _load("tables122").cfl_spread(record)
        assert spread["peak_time"] == pytest.approx(1.0)
        assert spread["peak_time_detecting"] == pytest.approx(1.0)
        assert spread["peak_time_quiet"] == 0.0

    def test_a_point_with_no_peak_is_left_out(self) -> None:
        """Fails if a point the release never reaches (peak 0) enters the score."""
        record = self._record()
        record["runs"]["0.1"]["points"]["dark"]["peak_time"] = 5.0
        spread = _load("tables122").cfl_spread(record)
        assert spread["peak_time"] == 0.0
        assert spread["peak_time_quiet"] == 0.0


class TestTheSpotClock:
    """The batch record's account of why the spot walls sum past the batch."""

    @staticmethod
    def _rows() -> list[dict]:
        # Two trial spots before the batch's start, then four of the batch: in
        # its first hour the walls are 1.1 of the date clock's time between the
        # stamps, in its second 0.9 (set-up between spots).
        stamps = [
            ("2026-12-26T09:58:00", 50.0),
            ("2026-12-26T09:59:00", 50.0),
            ("2026-12-26T10:10:00", 600.0),
            ("2026-12-26T10:20:00", 660.0),
            ("2026-12-26T11:10:00", 2700.0),
            ("2026-12-26T11:20:00", 540.0),
        ]
        return [{"finished": t, "wall_seconds": w} for t, w in stamps]

    def test_the_trial_and_the_hours_are_kept_apart(self) -> None:
        """Fails if the trial's spots are counted in the batch, or an hour's ratio is off."""
        clock = _load("batch122").spot_clock(self._rows(), "2026-12-26T10:00:00-08:00")
        assert (clock["trial_spots"], clock["trial_walls"]) == (2, 100.0)
        assert (clock["batch_spots"], clock["batch_walls"]) == (4, 4500.0)
        assert clock["batch_date_span"] == 4800.0
        hours = [(h["hour"], h["spots"]) for h in clock["by_hour"]]
        assert hours == [(0, 1), (1, 2)]
        assert clock["by_hour"][0]["walls_per_date_second"] == pytest.approx(1.1)
        assert clock["by_hour"][1]["walls_per_date_second"] == pytest.approx(0.9)


@pytest.mark.integration
@pytest.mark.skipif(
    not RECORDS_122.is_file(), reason=f"{RECORDS_122} is local (machine of record)"
)
class TestTheRound3Records:
    """Each of prompt 122's records is its script's output on the inputs it was made from."""

    def test_the_batch_record(self) -> None:
        module = _load("batch122")
        args = [
            str(RUNS_122 / "runs.log"),
            str(RUNS_122 / "spots.jsonl"),
            str(RECORDS_122),
        ]
        assert module.main([*args, "--check"]) == 0

    def test_the_headline_record(self) -> None:
        module = _load("headline122")
        assert module.main([str(RECORDS_122), "new", "--check"]) == 0

    def test_the_time_step_record(self) -> None:
        module = _load("cfl122")
        spot = json.loads((PROBE / "records" / "cfl122.json").read_text("utf-8"))[
            "spot"
        ]
        spot = os.environ.get("CFD_CFL_SPOT_122", spot)
        if not (RUNS_122 / f"{spot}_cfl01.h5").exists():
            pytest.skip("the time-step study's runs are local")
        assert module.main([str(RUNS_122), spot, "--check"]) == 0
