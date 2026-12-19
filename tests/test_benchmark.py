"""Unit tests for the benchmark harness summary printer in scripts/benchmark.py."""

from __future__ import annotations

import copy
import json
import math
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import benchmark  # noqa: E402 -- scripts/ is not a package; path set above

from src.boundary_staggered import (  # noqa: E402 -- follows sys.path.insert
    StaggeredBoundary,
)
from src.config import SOLVER_KEYS, SimConfig  # noqa: E402 -- follows sys.path.insert
from src.mesh import SOLID, Mesh  # noqa: E402 -- follows sys.path.insert
from src.solver_staggered import (  # noqa: E402 -- follows sys.path.insert
    StaggeredSolver,
    rule_version,
)
from src.staggered import FaceVelocities  # noqa: E402 -- follows sys.path.insert
from tests import (  # noqa: E402 -- follows sys.path.insert
    backstep_reference as reference,
)
from tests import (  # noqa: E402 -- follows sys.path.insert
    impinging_jet_reference as jet_reference,
)
from validation import (  # noqa: E402 -- follows sys.path.insert
    annex20,
    backstep,
    impinging_jet,
)
from validation.cases import (  # noqa: E402 -- follows sys.path.insert
    case_path,
    load_case,
    load_preset,
    with_pressure_preconditioner,
    with_velocity_step,
)
from validation.metrics import (  # noqa: E402 -- follows sys.path.insert
    MARCHI_REFERENCE,
    cavity_marchi_centerline_errors,
)


def _record(case: str, procs: int, wall: float, outer: int = 100) -> dict:
    """A minimal record with the fields the summary reads."""
    return {
        "method": "collocated-jacobi",
        "case": case,
        "environment": {"concurrent_processes": procs},
        "outcome": {"converged": True},
        "accuracy": {"value": 0.1},
        "work": {"outer_iterations": outer, "cell_updates": 1000},
        "time": {"wall_seconds": wall},
    }


def _write(path: Path, records: list[dict]) -> Path:
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    return path


@pytest.mark.unit
def test_summary_separates_rows_by_concurrent_processes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Rows of one case under different loads never pool into one wall-time row."""
    path = _write(
        tmp_path / "results.jsonl",
        [
            _record("val002_40x40", 1, 84.0),
            _record("val002_40x40", 1, 86.0),
            _record("val002_40x40", 2, 660.0),
        ],
    )
    benchmark.print_summary(path)
    lines = capsys.readouterr().out.splitlines()
    rows = [line for line in lines if line.startswith("collocated-jacobi")]
    assert len(rows) == 2
    procs_one = next(line for line in rows if " 1  2 " in line)
    procs_two = next(line for line in rows if " 2  1 " in line)
    assert "660.0" not in procs_one
    assert "660.0" in procs_two


@pytest.mark.unit
def test_summary_flags_case_recorded_under_mixed_load(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A case with rows at more than one concurrency gets a note naming the loads."""
    path = _write(
        tmp_path / "results.jsonl",
        [_record("val002_80x80", 1, 600.0), _record("val002_80x80", 2, 669.0)],
    )
    benchmark.print_summary(path)
    out = capsys.readouterr().out
    assert (
        "note: collocated-jacobi val002_80x80 has rows at concurrent_processes [1, 2]"
        in out
    )
    assert "not comparable" in out


@pytest.mark.unit
def test_summary_notes_mixed_load_across_cases(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Cases at different loads get a table-level note, as the 80x80 row did."""
    path = _write(
        tmp_path / "results.jsonl",
        [_record("val002_40x40", 1, 85.0), _record("val002_80x80", 2, 669.0)],
    )
    benchmark.print_summary(path)
    out = capsys.readouterr().out
    assert "note: rows above were recorded at concurrent_processes [1, 2]" in out
    assert "note: collocated-jacobi val002" not in out


@pytest.mark.unit
def test_summary_has_no_note_when_load_is_uniform(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Uniform load produces the table and nothing else."""
    path = _write(
        tmp_path / "results.jsonl",
        [_record("val001_80x40", 1, 150.0), _record("val001_80x40", 1, 152.0)],
    )
    benchmark.print_summary(path)
    out = capsys.readouterr().out
    assert "note:" not in out
    assert "procs" in out.splitlines()[0]


@pytest.mark.unit
def test_mixed_load_cases_detects_only_multi_load_pairs() -> None:
    """The helper reports exactly the (method, case) pairs with more than one load."""
    groups = {
        ("m", "a", 1): [],
        ("m", "a", 2): [],
        ("m", "b", 1): [],
    }
    assert benchmark.mixed_load_cases(groups) == {("m", "a")}


@pytest.mark.unit
def test_concurrent_rejects_values_below_one(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """--concurrent counts this process too, so zero and negatives fail at parse."""
    for value in ("0", "-1"):
        with pytest.raises(SystemExit) as exc:
            benchmark.main(["--concurrent", value, "--summary"])
        assert exc.value.code == 2
        err = capsys.readouterr().err
        assert "--concurrent" in err
        assert f"must be at least 1, got {value}" in err


@pytest.mark.unit
def test_summary_never_pools_two_references(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """One case scored on the old and the corrected Ghia table gets two error ranges.

    Without the reference in the row key the stored ghia_1982_re100 rows and
    the ghia_1982_re100_r2 rows would print as one range spanning both tables.
    """
    old = _record("val002_40x40", 1, 85.0)
    old["accuracy"] = {"value": 0.1893, "reference": "ghia_1982_re100"}
    new = _record("val002_40x40", 1, 86.0)
    new["accuracy"] = {"value": 0.0511, "reference": "ghia_1982_re100_r2"}
    benchmark.print_summary(_write(tmp_path / "results.jsonl", [old, new]))
    out = capsys.readouterr().out
    rows = [line for line in out.splitlines() if line.startswith("collocated-jacobi")]
    assert len(rows) == 2
    old_row = next(line for line in rows if line.endswith(" ghia_1982_re100"))
    new_row = next(line for line in rows if line.endswith(" ghia_1982_re100_r2"))
    assert "1.893e-01" in old_row
    assert "5.110e-02" not in old_row
    assert "5.110e-02" in new_row
    assert "1.893e-01" not in new_row
    assert (
        "note: collocated-jacobi val002_40x40 has rows scored against "
        "['ghia_1982_re100', 'ghia_1982_re100_r2']"
    ) in out


@pytest.mark.unit
def test_summary_never_pools_two_metrics(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """One case scored by the offset and true-centerline metrics gets two ranges.

    Both carry the same reference, so only the metric in the row key keeps
    them apart.
    """
    old = _record("val002_40x40", 1, 85.0)
    old["accuracy"] = {
        "metric": "max_normalized_centerline_error",
        "value": 0.0224,
        "reference": "ghia_1982_re100_r2",
    }
    new = _record("val002_40x40", 1, 86.0)
    new["accuracy"] = {
        "metric": "max_normalized_centerline_error_r2",
        "value": 0.0080,
        "reference": "ghia_1982_re100_r2",
    }
    benchmark.print_summary(_write(tmp_path / "results.jsonl", [old, new]))
    out = capsys.readouterr().out
    rows = [line for line in out.splitlines() if line.startswith("collocated-jacobi")]
    assert len(rows) == 2
    old_row = next(line for line in rows if " max_normalized_centerline_error " in line)
    new_row = next(
        line for line in rows if " max_normalized_centerline_error_r2 " in line
    )
    assert "2.240e-02" in old_row
    assert "8.000e-03" not in old_row
    assert "8.000e-03" in new_row
    assert "2.240e-02" not in new_row
    assert (
        "note: collocated-jacobi val002_40x40 has rows measured by "
        "['max_normalized_centerline_error', 'max_normalized_centerline_error_r2']"
    ) in out
    assert "scored against" not in out


@pytest.mark.unit
def test_harness_scores_the_cavity_on_the_true_centerlines() -> None:
    """A cavity record's accuracy is the Marchi metric on the true centerlines."""
    config = load_case("cavity", grid=(16, 16))
    mesh = Mesh(config)
    x, y = np.meshgrid(np.asarray(mesh.xc), np.asarray(mesh.yc))
    u, v = 0.3 + 0.8 * x, 0.3 + 0.8 * y
    accuracy = benchmark.accuracy_of("cavity", config, mesh, u, v)
    assert accuracy["metric"] == "max_normalized_centerline_error_cubic"
    assert accuracy == cavity_marchi_centerline_errors(config, mesh, u, v).as_dict()


@pytest.mark.unit
def test_accuracy_of_refuses_a_case_family_it_does_not_know() -> None:
    """A family other than poiseuille or cavity is refused, not scored as a cavity."""
    config = load_case("cavity", grid=(8, 8))
    mesh = Mesh(config)
    u = v = np.zeros((8, 8))
    for kind in ("couette", "", "Cavity"):
        with pytest.raises(ValueError, match="unknown case family"):
            benchmark.accuracy_of(kind, config, mesh, u, v)


@pytest.mark.integration
@pytest.mark.parametrize("family", ["poiseuille", "cavity"])
def test_harness_record_carries_its_family_metric_in_accuracy_and_trajectory(
    monkeypatch: pytest.MonkeyPatch, family: str
) -> None:
    """The record path scores each family on its own metric (test 21b F2).

    The test above reaches accuracy_of directly; a run_case that bypassed it
    would pass. Here the record's accuracy and its trajectory's last error
    come out of a short run, and the metric and reference are the family's.
    """
    raw = yaml.safe_load(case_path(family).read_text(encoding="utf-8"))
    raw["domain"]["nx"], raw["domain"]["ny"] = 8, 8
    raw["solver"].update(
        stopping_rule="error_estimate", convergence_tol=10.0, max_simple_iter=3
    )
    config = SimConfig.from_dict(raw)
    monkeypatch.setitem(benchmark.CASES, "tiny_family", (family, 8, 8))
    monkeypatch.setattr(benchmark, "load_preset", lambda case_id: config)
    row = benchmark.run_case("tiny_family", "staggered-cg", 1, 1)
    expected = {
        "poiseuille": ("l2_relative_error_u_midchannel", "analytical_poiseuille"),
        "cavity": ("max_normalized_centerline_error_cubic", MARCHI_REFERENCE),
    }[family]
    assert (row["accuracy"]["metric"], row["accuracy"]["reference"]) == expected
    assert row["trajectory"][-1]["error"] == row["accuracy"]["value"]


@pytest.mark.integration
def test_the_annex20_row_is_scored_by_the_allowance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """VAL-017's row: the lines from the final faces, pass or fail per scored line.

    Three outer iterations of the committed case on its own grid. The row's
    lines are the ones the same three iterations give when solved here, its
    value is the larger ratio of RMS to allowance over x = H and the jet, and
    its trajectory carries an error only in its last entry. Defects caught:
    the cell-centred field sampled; the smaller ratio as the value; an
    unscored line in the pass.
    """
    config = load_preset("val017_216x72")
    monkeypatch.setattr(config, "max_simple_iter", 3)
    monkeypatch.setattr(benchmark, "load_preset", lambda case_id: config)
    row = benchmark.run_case("val017_216x72", benchmark.DEFAULT_METHOD, 1, 1)
    accuracy = row["accuracy"]
    assert (accuracy["metric"], accuracy["reference"]) == (
        benchmark.ANNEX20_METRIC,
        benchmark.ANNEX20_REFERENCE,
    )

    mesh = Mesh(config)
    solver = StaggeredSolver(mesh, config, StaggeredBoundary(mesh, config))
    solver.solve_steady()
    assert solver.face_velocities is not None
    sampled = annex20.sample_lines(mesh, np.array(solver.face_velocities.u))
    scores = annex20.score_lines(sampled)
    for key, score in scores.items():
        assert accuracy["lines"][key] == {
            "rms": score.rms,
            "stations": score.stations,
            "allowance": score.allowance,
            "scored": key in annex20.SCORED_LINES,
            "pass": score.passed,
        }
    ratios = [scores[key].rms / scores[key].allowance for key in annex20.SCORED_LINES]
    assert ratios[0] != ratios[1]
    assert accuracy["value"] == max(ratios)
    # From rest, three iterations leave the room far from the data.
    assert accuracy["passed"] is False
    assert [entry["error"] for entry in row["trajectory"]] == [
        None,
        None,
        accuracy["value"],
    ]
    assert row["params"]["rule_version"] == rule_version(config) == 6
    assert row["params"]["turbulence"]["tol"] == config.turbulence.tol


@pytest.mark.unit
def test_the_annex20_value_and_pass_read_the_scored_lines_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """x = 2H and the floor are recorded but neither move the value nor fail the row.

    The sampler is replaced by the measurements, a whole u0 off on the two
    unscored lines. Defect caught: every line in the value and the pass,
    which the short run above cannot show, its scored lines being the worst.
    """
    values = {
        key: np.array(line.measured) + (1.0 if key in ("x6", "y0084") else 0.0)
        for key, line in annex20.LINES.items()
    }
    monkeypatch.setattr(annex20, "sample_lines", lambda mesh, u: values)
    faces = FaceVelocities.copy_of(np.zeros((2, 3)), np.zeros((3, 2)))
    accuracy = benchmark.annex20_accuracy(Mesh(load_preset("val017_216x72")), faces)
    assert accuracy["value"] == 0.0
    assert accuracy["passed"] is True
    for key in ("x6", "y0084"):
        assert accuracy["lines"][key]["rms"] == pytest.approx(1.0)
        assert accuracy["lines"][key]["pass"] is None
        assert accuracy["components"][f"rms_{key}"] == pytest.approx(1.0)


@pytest.mark.unit
def test_the_backstep_row_reads_each_component_from_its_own_report_entry() -> None:
    """The row's value, components and report against a second computation.

    The constructed field of tests/backstep_reference.py, whose every number
    is computed again there, goes through the real ``backstep.evaluate`` (no
    stand-in). The row's components are asserted by name against that
    computation: the Cp RMS is not the Cf RMS, Re_theta is not delta_99, and
    the centreline ratio is the computed one. Defects caught: a component
    read from the wrong report entry; a value taken from the wrong length.
    """
    config = load_preset("val019_656x60")
    mesh = Mesh(config)
    u, p, k = reference.fields(mesh)
    want = reference.expected(mesh, config, u, p, k)
    faces = FaceVelocities.copy_of(u, np.zeros((mesh.yc.size + 1, mesh.xc.size)))
    accuracy = benchmark.backstep_accuracy(mesh, config, faces, p, k)
    reference.assert_matches(accuracy["report"], want)
    x_r = want["x_r_over_h"]
    assert accuracy["value"] == pytest.approx(abs(x_r - 6.26) / 6.26, rel=1e-12)
    assert accuracy["passed"] is None
    components = accuracy["components"]
    named = {
        "x_r_over_h": x_r,
        "u_ref_over_measured": want["u_ref"]["over_measured"],
        "delta_99_over_h": want["inflow"]["delta_99_over_h"],
        "re_theta": want["inflow"]["re_theta"],
        "rms_cf": want["cf"]["rms"],
        "rms_cp": want["cp"]["rms"],
    }
    for station, errors in want["profiles"].items():
        named[f"rms_profile_x{station}"] = errors["rms"]
    assert set(components) == set(named)
    for name, value in named.items():
        assert components[name] == pytest.approx(value, rel=1e-10), name
    # The components must differ from one another for the check above to
    # tell a swapped pair.
    assert len({round(v, 12) for v in named.values()}) == len(named)


@pytest.mark.integration
def test_the_backstep_row_is_reported_not_scored(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """VAL-019's row: the comparison from the final faces, pressure and k, no pass.

    Three outer iterations of the committed case on its own grid. The row's
    report is the one the same three iterations give when evaluated here,
    its value the reattachment length's relative departure (NaN when the
    floor never reverses, as from rest it has not), ``passed`` None, and its
    trajectory carries an error only in its last entry. Defects caught: the
    cell-centred field read; a pass or fail recorded where no allowance is
    set; a value that is not the departure of x_r.
    """
    config = load_preset("val019_656x60")
    monkeypatch.setattr(config, "max_simple_iter", 3)
    monkeypatch.setattr(benchmark, "load_preset", lambda case_id: config)
    row = benchmark.run_case("val019_656x60", benchmark.DEFAULT_METHOD, 1, 1)
    accuracy = row["accuracy"]
    assert (accuracy["metric"], accuracy["reference"]) == (
        benchmark.BACKSTEP_METRIC,
        benchmark.BACKSTEP_REFERENCE,
    )
    assert accuracy["passed"] is None

    mesh = Mesh(config)
    solver = StaggeredSolver(mesh, config, StaggeredBoundary(mesh, config))
    _u, _v, p = solver.solve_steady()
    assert solver.face_velocities is not None and solver.turbulence_state is not None
    report = backstep.evaluate(
        mesh,
        config,
        np.array(solver.face_velocities.u),
        p,
        np.array(solver.turbulence_state.k),
    )
    assert accuracy["report"] == report
    x_r = report["x_r_over_h"]
    if x_r is None:
        assert math.isnan(accuracy["value"])
    else:
        assert accuracy["value"] == abs(x_r - 6.26) / 6.26
    assert accuracy["components"]["x_r_over_h"] == x_r
    assert (
        accuracy["components"]["rms_profile_x1.0"] == report["profiles"]["1.0"]["rms"]
    )
    assert accuracy["components"]["rms_cf"] == report["cf"]["rms"]
    errors = [entry["error"] for entry in row["trajectory"]]
    assert errors[:2] == [None, None] and len(errors) == 3
    assert errors[2] is accuracy["value"] or errors[2] == accuracy["value"]
    assert row["params"]["rule_version"] == rule_version(config) == 6
    assert row["grid"]["y"]["stretch_ratio"] > 1.0


@pytest.mark.unit
def test_the_backstep_value_is_the_departure_of_the_reattachment_length(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """x_r 5.0 H gives |5.0 - 6.26| / 6.26; no reattachment is NaN; none passes."""
    template = {
        "u_ref": {"computed": 44.2, "over_measured": 1.0},
        "inflow": {"delta_99_over_h": 1.5, "re_theta": 5000.0},
        "profiles": {"1.0": {"rms": 0.1, "max_abs": 0.2, "stations": 28}},
        "cf": {"rms": 1e-4, "max_abs": 2e-4, "stations": 20},
        "cp": {"rms": 0.01, "max_abs": 0.02, "stations": 33},
    }
    faces = FaceVelocities.copy_of(np.zeros((2, 3)), np.zeros((3, 2)))
    config = load_preset("val019_656x60")
    mesh = Mesh(config)
    for x_r, expected in ((5.0, abs(5.0 - 6.26) / 6.26), (None, float("nan"))):
        monkeypatch.setattr(
            backstep,
            "evaluate",
            lambda *_a, x_r=x_r, **_k: {**template, "x_r_over_h": x_r},
        )
        accuracy = benchmark.backstep_accuracy(
            mesh, config, faces, np.zeros((2, 2)), np.ones((2, 2))
        )
        if x_r is None:
            assert math.isnan(accuracy["value"])
        else:
            assert accuracy["value"] == pytest.approx(expected)
        assert accuracy["passed"] is None
        assert accuracy["components"]["x_r_over_h"] == x_r
        assert accuracy["components"]["rms_profile_x1.0"] == 0.1


@pytest.mark.unit
def test_the_impinging_jet_row_reads_each_component_from_its_own_report_entry() -> None:
    """The row's value, components and report against a second computation.

    The constructed field of tests/impinging_jet_reference.py, whose every
    number is computed again there, goes through the real
    ``impinging_jet.evaluate`` (no stand-in). The row's value is the whole
    centreline's RMS and each component is asserted by name against that
    computation. Defects caught: a component read from the wrong report
    entry; the value taken from the free-jet part instead of the whole line.
    """
    config = load_preset("val020_272x90")
    mesh = Mesh(config)
    v, k = jet_reference.fields(mesh, config)
    want = jet_reference.expected(mesh, config, v, k)
    faces = FaceVelocities.copy_of(np.zeros((mesh.yc.size, mesh.xc.size + 1)), v)
    accuracy = benchmark.impinging_jet_accuracy(mesh, config, faces, k)
    jet_reference.assert_matches(accuracy["report"], want)
    assert accuracy["value"] == pytest.approx(
        want["centreline"]["all"]["rms"], rel=1e-12
    )
    assert accuracy["value"] != pytest.approx(want["centreline"]["free_jet"]["rms"])
    assert accuracy["passed"] is None
    assert (accuracy["metric"], accuracy["reference"]) == (
        benchmark.IMPINGING_JET_METRIC,
        benchmark.IMPINGING_JET_REFERENCE,
    )
    named = {
        "rms_centreline_free_jet": want["centreline"]["free_jet"]["rms"],
        "rms_centreline_impingement": want["centreline"]["impingement"]["rms"],
        "potential_core_w": want["potential_core_w"]["computed"],
        "decay_rate": want["decay_rate"]["computed"],
        "spreading_rate": want["half_width"]["spreading_rate"]["computed"],
        "rms_half_width_w": want["half_width"]["errors"]["rms"],
        "stagnation_k_ratio_isotropic": want["stagnation"]["ratio_isotropic"],
        "stagnation_k_ratio_isotropic_ring": want["stagnation"]["ring_ratio_isotropic"],
        "plate_y_star_median": want["y_star"]["median"],
    }
    components = accuracy["components"]
    assert set(components) == set(named)
    for name, value in named.items():
        assert components[name] == pytest.approx(value, rel=1e-10), name
    # The components must differ from one another for the check above to
    # tell a swapped pair.
    assert len({round(v, 12) for v in named.values()}) == len(named)


@pytest.mark.integration
def test_the_impinging_jet_row_is_reported_not_scored(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """VAL-020's row: the whole comparison from the final faces and k, no pass.

    Three outer iterations of the committed case on its own grid. The row's
    report is the one the same three iterations give when evaluated here,
    its value the centreline's RMS, ``passed`` None, and its trajectory
    carries an error only in its last entry. Defects caught: the
    cell-centred field read; a pass or fail recorded where no allowance is
    set; a value that is not the centreline's RMS.
    """
    config = load_preset("val020_272x90")
    monkeypatch.setattr(config, "max_simple_iter", 3)
    monkeypatch.setattr(benchmark, "load_preset", lambda case_id: config)
    row = benchmark.run_case("val020_272x90", benchmark.DEFAULT_METHOD, 1, 1)
    accuracy = row["accuracy"]
    assert (accuracy["metric"], accuracy["reference"]) == (
        benchmark.IMPINGING_JET_METRIC,
        benchmark.IMPINGING_JET_REFERENCE,
    )
    assert accuracy["passed"] is None

    mesh = Mesh(config)
    solver = StaggeredSolver(mesh, config, StaggeredBoundary(mesh, config))
    solver.solve_steady()
    assert solver.face_velocities is not None and solver.turbulence_state is not None
    report = impinging_jet.evaluate(
        mesh,
        config,
        np.array(solver.face_velocities.v),
        np.array(solver.turbulence_state.k),
    )
    assert accuracy["report"] == report
    assert accuracy["value"] == report["centreline"]["all"]["rms"]
    assert (
        accuracy["components"]["rms_centreline_free_jet"]
        == report["centreline"]["free_jet"]["rms"]
    )
    assert (
        accuracy["components"]["stagnation_k_ratio_isotropic"]
        == report["stagnation"]["ratio_isotropic"]
    )
    errors = [entry["error"] for entry in row["trajectory"]]
    assert errors[:2] == [None, None] and len(errors) == 3
    assert errors[2] is accuracy["value"] or errors[2] == accuracy["value"]
    assert row["params"]["rule_version"] == rule_version(config) == 6
    assert row["grid"]["y"]["stretch_ratio"] > 1.0
    assert row["grid"]["x"]["stretch_ratio"] == 1.0


@pytest.mark.integration
def test_harness_row_takes_the_cap_from_the_solver(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A capped error_estimate solve is recorded as not converged, with its rule.

    Its last residual is below convergence_tol 10, so the old computation from
    the residual would have recorded it as converged. The row carries the
    rule's version (review 28 B1; defect caught: the harness omits it).
    """
    raw = yaml.safe_load(case_path("cavity").read_text(encoding="utf-8"))
    raw["domain"]["nx"] = raw["domain"]["ny"] = 6
    raw["solver"].update(
        stopping_rule="error_estimate", convergence_tol=10.0, max_simple_iter=20
    )
    config = SimConfig.from_dict(raw)
    monkeypatch.setitem(benchmark.CASES, "tiny_cavity", ("cavity", 6, 6))
    monkeypatch.setattr(benchmark, "load_preset", lambda case_id: config)
    row = benchmark.run_case("tiny_cavity", "staggered-cg", 10, 1)
    assert row["outcome"] == {
        "converged": False,
        "stop_reason": "max_simple_iter",
        "pressure_cap_hits": 0,
    }
    assert row["work"]["outer_iterations"] == 20
    assert row["trajectory"][-1]["residual"] < 10.0
    assert row["params"]["stopping_rule"] == "error_estimate"
    # Read from the solver since ECR-002 step 6: 6 for every solve since prompt 121.
    assert row["params"]["rule_version"] == rule_version(config) == 6


@pytest.mark.unit
def test_summary_never_pools_two_rule_versions(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """error_estimate rows differing only in version get two rows and a note.

    A row without rule_version ran version 2. Defect caught: the version
    dropped from the summary key (review 28 B1).
    """
    old = _record("val001_80x40", 1, 100.9, outer=3154)
    new = _record("val001_80x40", 1, 128.2, outer=3988)
    old["params"] = {"stopping_rule": "error_estimate"}
    new["params"] = {"stopping_rule": "error_estimate", "rule_version": 3}
    benchmark.print_summary(_write(tmp_path / "results.jsonl", [old, new]))
    out = capsys.readouterr().out
    rows = [line for line in out.splitlines() if line.startswith("collocated-jacobi")]
    assert len(rows) == 2
    v2 = next(line for line in rows if " error_estimate   2 " in line)
    v3 = next(line for line in rows if " error_estimate   3 " in line)
    assert " 3154..3154" in v2 and "3988" not in v2
    assert " 3988..3988" in v3 and "3154" not in v3
    assert "has error_estimate rows under rule versions ['2', '3']" in out


@pytest.mark.unit
def test_summary_never_pools_two_rules(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Rows differing only in stopping rule get two rows; no key means velocity_step."""
    old = _record("val001_80x40", 1, 85.0, outer=570)
    new = _record("val001_80x40", 1, 96.0, outer=3154)
    new["params"] = {"stopping_rule": "error_estimate"}
    benchmark.print_summary(_write(tmp_path / "results.jsonl", [old, new]))
    out = capsys.readouterr().out
    rows = [line for line in out.splitlines() if line.startswith("collocated-jacobi")]
    assert len(rows) == 2
    old_row = next(line for line in rows if " velocity_step " in line)
    new_row = next(line for line in rows if " error_estimate " in line)
    assert " 570..570 " in old_row and "3154" not in old_row
    assert " 3154..3154" in new_row and "570" not in new_row
    assert (
        "note: collocated-jacobi val001_80x40 has rows under "
        "['error_estimate', 'velocity_step']"
    ) in out


@pytest.mark.unit
def test_summary_prints_stored_collocated_rows_beside_staggered_ones(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The retired methods' stored rows still summarize beside the staggered-cg rows.

    The results file is append-only: its collocated-jacobi rows are ECR-001's
    before-and-after evidence and its staggered-jacobi rows the laminar
    baseline ECR-003 step 2 retakes. Defect caught: the summary filtered
    records to the runnable METHODS, which drops every one of them. Rows
    group by method, so the old and the new labels never pool.
    """
    jacobi = _record("val002_20x20", 1, 13.0) | {"method": "staggered-jacobi"}
    cg = _record("val002_20x20", 1, 9.0) | {"method": "staggered-cg"}
    path = _write(
        tmp_path / "results.jsonl", [_record("val002_20x20", 1, 13.5), jacobi, cg]
    )
    benchmark.print_summary(path)
    out = capsys.readouterr().out
    rows = [line for line in out.splitlines() if "val002_20x20" in line]
    assert [row.split()[0] for row in rows] == [
        "collocated-jacobi",
        "staggered-cg",
        "staggered-jacobi",
    ]
    for retired in ("collocated-jacobi", "staggered-jacobi"):
        assert retired in benchmark.CELL_UPDATE_DEFINITIONS
        assert retired not in benchmark.METHODS


@pytest.mark.unit
def test_run_case_refuses_the_retired_staggered_jacobi_label_by_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The Jacobi-era label takes no new row: refused with the change that retired it.

    Defect caught: the label left in METHODS, so a new row could claim the
    sweep the solver no longer runs.
    """
    monkeypatch.setitem(benchmark.CASES, "tiny_cavity", ("cavity", 6, 6))
    with pytest.raises(ValueError, match=r"staggered-jacobi.*2026-10-06.*ECR-003"):
        benchmark.run_case("tiny_cavity", "staggered-jacobi", 10, 1)
    assert benchmark.METHODS == ("staggered-mgcg", "staggered-cg")
    assert benchmark.DEFAULT_METHOD == "staggered-mgcg"


@pytest.mark.unit
def test_summary_keeps_the_multigrid_label_apart_from_the_diagonal_one(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A staggered-mgcg row never pools with a staggered-cg row of its case (prompt 54).

    Defect caught: both preconditioners filed under one label, so a stored
    diagonal-preconditioned row and a new multigrid row would summarize as
    one median.
    """
    cg = _record("val002_20x20", 1, 9.0) | {"method": "staggered-cg"}
    mg = _record("val002_20x20", 1, 5.0) | {"method": "staggered-mgcg"}
    benchmark.print_summary(_write(tmp_path / "results.jsonl", [cg, cg, mg]))
    rows = [
        line.split()
        for line in capsys.readouterr().out.splitlines()
        if "val002_20x20" in line
    ]
    assert [row[0] for row in rows] == ["staggered-cg", "staggered-mgcg"]
    assert [row[5] for row in rows] == ["2", "1"]


@pytest.mark.unit
def test_each_label_names_its_preconditioner_and_its_cell_update_definition() -> None:
    """The label table, the methods and the work definitions agree, one per label."""
    assert benchmark.STAGGERED_METHOD == "staggered-mgcg"
    assert benchmark.METHOD_PRECONDITIONERS == {
        "staggered-mgcg": "multigrid",
        "staggered-cg": "jacobi",
    }
    assert set(benchmark.METHOD_PRECONDITIONERS) == set(benchmark.METHODS)
    for method in benchmark.METHODS:
        assert method in benchmark.CELL_UPDATE_DEFINITIONS
    definitions = benchmark.CELL_UPDATE_DEFINITIONS
    assert "multigrid" in definitions["staggered-mgcg"]
    assert "multigrid" not in definitions["staggered-cg"]
    assert "diagonal scaling" in definitions["staggered-cg"]


@pytest.mark.integration
def test_a_row_runs_the_preconditioner_its_label_names(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each label runs its own preconditioner, whatever the case file names.

    The case is loaded with the opposite preconditioner, so a label that
    left the file's choice alone would record the wrong one. Multigrid takes
    fewer CG iterations than the diagonal on the same case. Defect caught:
    run_case ignoring the label's preconditioner, so a row claims a solver it
    did not run.
    """
    real = benchmark.load_preset
    monkeypatch.setitem(benchmark.CASES, "tiny_cavity", ("cavity", 12, 12))
    rows = {}
    for method, opposite in (
        ("staggered-mgcg", "jacobi"),
        ("staggered-cg", "multigrid"),
    ):
        monkeypatch.setattr(
            benchmark,
            "load_preset",
            lambda case_id, o=opposite: with_pressure_preconditioner(
                with_velocity_step(real(case_id)), o
            ),
        )
        rows[method] = benchmark.run_case("tiny_cavity", method, 10, 1)
    assert rows["staggered-mgcg"]["method"] == "staggered-mgcg"
    assert rows["staggered-mgcg"]["params"]["pressure_preconditioner"] == "multigrid"
    assert rows["staggered-cg"]["method"] == "staggered-cg"
    assert rows["staggered-cg"]["params"]["pressure_preconditioner"] == "jacobi"
    assert "multigrid" in rows["staggered-mgcg"]["work"]["cell_update_definition"]
    mg_work, cg_work = (rows[m]["work"] for m in ("staggered-mgcg", "staggered-cg"))
    assert mg_work["inner_iterations"] < cg_work["inner_iterations"]


@pytest.mark.unit
def test_with_pressure_preconditioner_copies_and_refuses_unknown_names() -> None:
    """The helper sets the key on a copy, keeps the original, refuses a bad name."""
    config = load_case("cavity", grid=(6, 6))
    assert config.pressure_preconditioner == "multigrid"
    other = with_pressure_preconditioner(config, "jacobi")
    assert other.pressure_preconditioner == "jacobi"
    assert config.pressure_preconditioner == "multigrid"
    assert other is not config and other.nx == config.nx
    with pytest.raises(ValueError, match="must be one of"):
        with_pressure_preconditioner(config, "amg")


@pytest.mark.unit
def test_every_solver_key_is_recorded_from_the_one_list() -> None:
    """GitHub issue 38: the harness reads SOLVER_KEYS, so a new key is in every row.

    Defect caught: a second list in the harness that a new key is not added to.
    """
    config = with_velocity_step(load_case("cavity", grid=(6, 6)))
    params = benchmark.solver_parameters(config)
    assert list(params) == list(SOLVER_KEYS)
    assert params["pressure_rtol"] == config.pressure_rtol == 1e-8
    assert not hasattr(benchmark, "SOLVER_PARAMETERS")


@pytest.mark.integration
def test_staggered_velocity_step_stop_has_the_collocated_label(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A staggered velocity_step row says what every stored row says.

    Both case files name error_estimate, so the rule is set in memory.
    """
    real = benchmark.load_preset
    monkeypatch.setattr(
        benchmark, "load_preset", lambda case_id: with_velocity_step(real(case_id))
    )
    monkeypatch.setitem(benchmark.CASES, "tiny_cavity", ("cavity", 6, 6))
    row = benchmark.run_case("tiny_cavity", "staggered-cg", 10, 1)
    assert row["params"]["stopping_rule"] == "velocity_step"
    assert "rule_version" not in row["params"]
    assert row["outcome"] == {
        "converged": True,
        "stop_reason": "residual_below_tol",
        "pressure_cap_hits": 0,
    }
    # GitHub issue 38: every accepted solver key is in the row's params, read
    # from the one list in src/config.py.
    assert set(SOLVER_KEYS) <= set(row["params"])
    assert row["params"]["pressure_rtol"] == 1e-8
    assert "pressure_tol" not in row["params"]
    assert row["method"] == "staggered-cg" != benchmark.STAGGERED_METHOD
    assert row["params"]["pressure_preconditioner"] == "jacobi"
    assert "conjugate gradient" in row["work"]["cell_update_definition"]
    assert set(row["work"]) == {
        "outer_iterations",
        "inner_iterations",
        "inner_products",
        "cell_updates",
        "cell_update_definition",
    }
    # Each correction forms one product per iteration and at least one for
    # the exit check (review 37 S5); the schema was raised with the keys.
    work = row["work"]
    assert work["inner_products"] >= work["inner_iterations"] + work["outer_iterations"]
    # Raised to 3 with params.backend (prompt 96).
    assert row["schema_version"] == benchmark.SCHEMA_VERSION == 3
    assert row["params"]["backend"] == "reference"


@pytest.mark.unit
def test_harness_builds_a_wall_clustered_preset_on_its_clustered_mesh(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The preset's mesh reaches the solver; the solve is stopped at construction."""
    meshes: list[Mesh] = []

    class ConstructedError(Exception):
        pass

    class Spy(StaggeredSolver):
        def __init__(self, mesh: Mesh, *args: object) -> None:
            meshes.append(mesh)
            raise ConstructedError

    monkeypatch.setattr(benchmark, "StaggeredSolver", Spy)
    monkeypatch.setitem(benchmark.CASES, "tiny_clustered", ("poiseuille", 12, 6))
    monkeypatch.setattr(
        "validation.cases.WALL_CLUSTERED_GRIDS", frozenset({"tiny_clustered"})
    )
    with pytest.raises(ConstructedError):
        benchmark.run_case("tiny_clustered", "staggered-cg", 10, 1)
    assert meshes[0].dy_cell[0] == pytest.approx(0.1 * 0.5 / 6, rel=1e-12)
    assert meshes[0].stretch_ratio_x == 1.0


@pytest.mark.integration
def test_harness_row_records_each_axis_clustering(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test 25 T2: the stretched preset's row names its mesh, apart from its twin's.

    The real presets are loaded and capped at two outer iterations in memory.
    """
    real = benchmark.load_preset

    def capped(case_id: str) -> SimConfig:
        config = copy.copy(real(case_id))
        config.max_simple_iter = 2
        return config

    monkeypatch.setattr(benchmark, "load_preset", capped)
    uniform, stretched = (
        benchmark.run_case(case_id, "staggered-cg", 10, 1)["grid"]
        for case_id in ("val001_80x40", "val001_80x40_stretched")
    )
    assert uniform == {
        "nx": 80,
        "ny": 40,
        "x": {"stretch_ratio": 1.0, "min_wall_spacing": pytest.approx(1.0 / 80)},
        "y": {"stretch_ratio": 1.0, "min_wall_spacing": pytest.approx(0.5 / 40)},
    }
    assert (stretched["nx"], stretched["ny"], stretched["x"]) == (
        80,
        40,
        uniform["x"],
    )
    assert stretched["y"]["min_wall_spacing"] == pytest.approx(0.00125, rel=1e-12)
    assert stretched["y"]["stretch_ratio"] == pytest.approx(1.2057, abs=1e-4)


@pytest.mark.unit
def test_the_product_preset_is_the_file_on_its_own_grid() -> None:
    """``val018_320x120`` loads the product file on 320x120 with its own tolerance.

    mass_imbalance_tol is conservation_limit rho V_min / t_end, V_min the smallest cell
    area (configs/clean_room_default.yaml's comment), which is the file's
    1.25e-9 on this grid (test 56 S1).
    """
    config = load_preset("val018_320x120")
    assert (config.nx, config.ny) == (320, 120)
    v_min = (config.room_width / config.nx) * (config.room_height / config.ny)
    expected = config.transport.conservation_limit * config.rho * v_min / config.t_end
    assert config.mass_imbalance_tol == pytest.approx(expected, rel=1e-12)
    assert config.mass_imbalance_tol == 1.25e-9
    # Prompt 121's grid study: the file on 160x60 and 640x240, its tolerance
    # the file's own as on every product grid the scenarios run.
    for name, grid in (("val018_160x60", (160, 60)), ("val018_640x240", (640, 240))):
        other = load_preset(name)
        assert (other.nx, other.ny) == grid
        assert other.mass_imbalance_tol == config.mass_imbalance_tol


def _product_config(max_simple_iter: int) -> SimConfig:
    """The product file on the 40x15 grid, capped, for a short harness run."""
    raw = yaml.safe_load(case_path("product").read_text(encoding="utf-8"))
    raw["domain"]["nx"], raw["domain"]["ny"] = 40, 15
    raw["solver"]["max_simple_iter"] = max_simple_iter
    return SimConfig.from_dict(raw)


@pytest.mark.unit
def test_the_product_value_is_the_outer_count_over_the_cap() -> None:
    """VAL-018's row by hand: value, pass and the core median on a planted field.

    The core is the non-SOLID cells above the equipment tops (2.0 m); nu_t
    is planted at 10 nu there and 1,000 nu below, so a median over every
    cell, or over the SOLID cells, would not read 10. Just under half the
    core holds 20 nu, so its mean is near 15 while its median stays 10, and
    a core read above the lowest top (the hood bench's, 0.9 m) takes in the
    gaps between 0.9 and 2.0 m at 1,000 nu, which moves its median to 20
    (test 56 S1). Defects caught: a value that is not outer over cap; a pass
    recorded for a capped solve; a core that includes the gaps or the
    obstacles, or is read above the lowest top; a mean for the median.
    """
    config = _product_config(10000)
    mesh = Mesh(config)
    nu = config.mu / config.rho
    nu_t = np.full(mesh.cell_type.shape, 1000.0 * nu)
    above = np.broadcast_to(np.asarray(mesh.yc)[:, None] > 2.0, nu_t.shape)
    nu_t[above] = 10.0 * nu
    rows, cols = np.nonzero(above & (mesh.cell_type != SOLID))
    # (n - 1) // 2 cells at 20 nu leave the middle of the sorted core at 10.
    skewed = (rows.size - 1) // 2
    nu_t[rows[:skewed], cols[:skewed]] = 20.0 * nu
    gaps = (
        (mesh.cell_type != SOLID)
        & (np.asarray(mesh.yc)[:, None] > 0.9)
        & (np.asarray(mesh.yc)[:, None] < 2.0)
    )
    # Enough gap cells at 1,000 nu that the wider core's middle is a 20.
    assert np.count_nonzero(gaps) > 2
    imbalance = np.zeros(mesh.cell_type.shape)
    imbalance[3, 7] = -4.0e-9
    imbalance[9, 2] = 2.5e-9
    row = benchmark.product_accuracy(mesh, config, 2500, True, imbalance, nu_t)
    assert (row["metric"], row["reference"]) == (
        benchmark.PRODUCT_METRIC,
        benchmark.PRODUCT_REFERENCE,
    )
    assert row["value"] == 0.25
    assert row["passed"] is True
    assert row["components"] == {
        "outer_iterations": 2500,
        "max_simple_iter": 10000,
        "worst_cell_imbalance": 4.0e-9,
        "mass_imbalance_tol": config.mass_imbalance_tol,
        "core_nu_t_over_nu_median": pytest.approx(10.0, rel=1e-12),
    }
    capped = benchmark.product_accuracy(mesh, config, 10000, False, imbalance, nu_t)
    assert capped["value"] == 1.0
    assert capped["passed"] is False


@pytest.mark.integration
def test_the_product_row_reports_the_stop_from_the_solver(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """VAL-018's row: three outer iterations of the product file on 40x15.

    The cap stops the solve, so the row's value is 1 and its pass False;
    the components are the solver's own last imbalance and final nu_t; the
    trajectory carries an error in its last entry only; the params record
    the turbulence section and rule version 5. Defects caught: a pass
    recorded for a capped solve; a row scored from the cell-centred field;
    a family dispatched to the laminar scorer, which would raise.
    """
    config = _product_config(3)
    monkeypatch.setattr(benchmark, "load_preset", lambda case_id: config)
    row = benchmark.run_case("val018_320x120", benchmark.DEFAULT_METHOD, 1, 1)
    accuracy = row["accuracy"]
    assert accuracy["metric"] == benchmark.PRODUCT_METRIC
    assert accuracy["value"] == 1.0
    assert accuracy["passed"] is False
    assert row["outcome"]["converged"] is False
    assert row["outcome"]["stop_reason"] == "max_simple_iter"
    assert row["work"]["outer_iterations"] == 3

    mesh = Mesh(config)
    solver = StaggeredSolver(mesh, config, StaggeredBoundary(mesh, config))
    solver.solve_steady()
    assert solver.turbulence_state is not None
    expected = benchmark.product_accuracy(
        mesh,
        config,
        3,
        solver.converged,
        solver.last_mass_imbalance,
        np.array(solver.turbulence_state.nu_t),
    )
    assert accuracy == expected
    assert accuracy["components"]["worst_cell_imbalance"] > 0.0
    errors = [entry["error"] for entry in row["trajectory"]]
    assert errors[:2] == [None, None] and len(errors) == 3
    assert errors[2] == accuracy["value"]
    assert row["params"]["rule_version"] == rule_version(config) == 6
    assert row["params"]["turbulence"]["variant"] == "standard"
    assert row["params"]["turbulence"]["advection_scheme"] == "upwind"


@pytest.mark.unit
def test_a_row_names_its_backend_and_an_old_row_reads_as_the_reference(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """``params.backend`` (schema 3, prompt 96); rows of schema 2 ran on the reference.

    The summary keeps the backends apart and notes a case with rows on both.
    Defect caught: an old row read as the core, or pooled with core rows.
    """
    old = _record("val002_40x40", 1, 84.0)
    assert "backend" not in old.get("params", {})
    assert benchmark.row_backend(old) == "reference"
    new = copy.deepcopy(old)
    new.setdefault("params", {})["backend"] = "core"
    new["time"]["wall_seconds"] = 12.0
    assert benchmark.row_backend(new) == "core"
    benchmark.print_summary(_write(tmp_path / "results.jsonl", [old, new]))
    out = capsys.readouterr().out
    rows = [line for line in out.splitlines() if line.startswith("collocated-jacobi")]
    assert len(rows) == 2
    # A reference row prints as before the key; a core row is marked at its end.
    reference_row = next(row for row in rows if "84.0" in row)
    core_row = next(row for row in rows if "12.0" in row)
    assert not reference_row.endswith(")") and core_row.endswith(" (core)")
    assert "rows on the backends ['core', 'reference']" in out


@pytest.mark.unit
def test_the_harness_builds_the_solver_through_the_backend_factory(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """run_case hands the case to ``core_backend.steady_solver`` with its backend.

    The factory is replaced by a spy that stops the run at construction, so the
    test reads what the harness asked for. Defect caught: the harness building
    ``StaggeredSolver`` itself, which a ``--backend core`` row would not run.
    """
    seen: list[str] = []

    class BuiltError(Exception):
        pass

    def spy(mesh: Mesh, config: SimConfig, boundary: object, **keys: object) -> None:
        seen.append(config.backend)
        assert keys["reference"] is benchmark.StaggeredSolver
        raise BuiltError

    monkeypatch.setattr(benchmark, "steady_solver", spy)
    with pytest.raises(BuiltError):
        benchmark.run_case("val002_20x20", "staggered-mgcg", 10, 1)
    assert seen == ["reference"]


@pytest.mark.unit
def test_the_harness_asks_the_factory_for_the_core_under_backend_core(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """run_case under ``core`` hands the factory a configuration that names it.

    The compiled module is replaced by an empty one so that the harness's own
    look for it passes where the core is not built, and the factory by a spy that
    stops the run at construction, as the test above does for the reference.
    Defect caught: ``run_case`` building and recording the default backend
    whatever it is asked (test 96 S1, review 96 S6).
    """
    monkeypatch.setitem(sys.modules, "_cfdcore", types.ModuleType("_cfdcore"))
    seen: list[tuple[str, str]] = []

    class BuiltError(Exception):
        pass

    def spy(mesh: Mesh, config: SimConfig, boundary: object, **keys: object) -> None:
        seen.append((config.backend, config.merged_mapping()["solver"]["backend"]))
        raise BuiltError

    monkeypatch.setattr(benchmark, "steady_solver", spy)
    with pytest.raises(BuiltError):
        benchmark.run_case("val002_20x20", "staggered-mgcg", 10, 1, "core")
    assert seen == [("core", "core")]


@pytest.mark.integration
def test_a_cuda_row_names_the_stages_on_the_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A row run under cuda records ``params.device_stages``; the other backends' have none.

    The compiled module is a stand-in that finds a device, and the factory
    builds the reference's solver, so the row is a CPU timing under the cuda
    key: its parameters name the stages on the device, the march and the flow
    solve, so that it cannot read as a device's (review 99 S5).

    Defect caught: a cuda row indistinguishable from the CPU core's.
    """
    answer = {"built": True, "available": True, "reason": "", "name": "stand-in"}
    monkeypatch.setitem(
        sys.modules, "_cfdcore", types.SimpleNamespace(cuda_device=lambda: dict(answer))
    )

    def reference(mesh: Mesh, config: SimConfig, boundary: object, **keys: object):
        return keys["reference"](mesh, config, boundary)

    monkeypatch.setattr(benchmark, "steady_solver", reference)
    rows = {
        backend: benchmark.run_case("val002_20x20", "staggered-mgcg", 10, 1, backend)
        for backend in ("reference", "core", "cuda")
    }
    assert rows["cuda"]["params"]["backend"] == "cuda"
    assert rows["cuda"]["params"]["device_stages"] == ["march", "flow"]
    for backend in ("reference", "core"):
        assert rows[backend]["params"]["backend"] == backend
        assert "device_stages" not in rows[backend]["params"]


@pytest.mark.unit
def test_the_harness_hands_its_backend_option_to_run_case(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """``main --backend core`` calls ``run_case`` with ``core`` as its backend.

    Defect caught: the option parsed and not handed on, so that a ``--backend
    core`` run built and recorded the reference (test 96 S1).
    """
    calls: list[tuple] = []
    record = {
        "work": {"outer_iterations": 3},
        "time": {"wall_seconds": 0.5},
        "accuracy": {"value": 0.25},
    }

    def spy(*arguments: object) -> dict:
        calls.append(arguments)
        return record

    monkeypatch.setattr(benchmark, "run_case", spy)
    results = tmp_path / "rows.jsonl"
    for extra, backend in (([], "reference"), (["--backend", "core"], "core")):
        calls.clear()
        arguments = ["--cases", "val002_20x20", "--repeats", "1", "--results"]
        assert benchmark.main([*arguments, str(results), *extra]) == 0
        assert calls == [("val002_20x20", "staggered-mgcg", 10, 1, backend)]
