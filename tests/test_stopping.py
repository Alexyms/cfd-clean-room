"""Unit tests for src/stopping.py on synthetic step histories.

Each test names the planted defect it was shown to catch.
"""

import dataclasses
import math

import numpy as np
import pytest

from src.stopping import (
    RATE_WINDOW,
    ErrorEstimateRule,
    ImbalanceSummary,
    IterationState,
    viscosity_scale,
)

SCALE = 0.1
# VAL-001's flux scale, rho 1 times 0.1 m/s through 0.5 m. Not 1, so a rule
# that forgot to divide by it would be caught.
FLUX = 0.05
# An iteration whose own solves met their stops (rule version 6).
INNER = {"pressure_capped": False, "solves_converged": True}


def _rule() -> ErrorEstimateRule:
    """The rule at the default tolerances, 1e-6 and 1e-10."""
    return ErrorEstimateRule(SCALE, FLUX, 1e-6, 1e-10, hold=1)


def _summary(
    worst: float = 0.0, absolute_sum: float = 0.0, signed_sum: float = 0.0
) -> ImbalanceSummary:
    """Imbalance readings, zero unless given."""
    return ImbalanceSummary(
        worst=worst, absolute_sum=absolute_sum, signed_sum=signed_sum
    )


def _feed(rule: ErrorEstimateRule, steps: np.ndarray, worst: float = 0.0) -> list[bool]:
    """Feed a history one step at a time with a fixed worst and no summed imbalance."""
    return [rule.update(float(s), lambda: _summary(worst), **INNER) for s in steps]


def _geometric(rho: float, n: int, last: float) -> np.ndarray:
    """n steps falling by rho per iteration and ending at last."""
    return last * rho ** (np.arange(n) - (n - 1.0))


@pytest.mark.unit
@pytest.mark.parametrize("rho", [0.5, 0.9, 0.9999])
def test_estimate_is_step_rho_over_one_minus_rho(rho: float) -> None:
    """Defects caught: the step alone as the estimate; 1 + rho in the denominator."""
    rule = _rule()
    _feed(rule, _geometric(rho, RATE_WINDOW + 20, 1e-7))
    expected = 1e-7 * rho / (1.0 - rho) / SCALE
    assert rule.estimate_history[-1] == pytest.approx(expected, rel=1e-9)


@pytest.mark.unit
def test_small_steps_at_a_slow_rate_do_not_converge() -> None:
    """False convergence: steps of 1e-9 of the scale at rho = 0.9999 leave 1e-5.

    The same history passes a step test at 1e-6 from its first entry.
    """
    steps = _geometric(0.9999, 3 * RATE_WINDOW, 1e-9 * SCALE)
    assert np.all(steps / SCALE < 1e-6)
    rule = _rule()
    assert not any(_feed(rule, steps))
    assert rule.estimate_history[-1] == pytest.approx(1e-9 * 0.9999 / 1e-4)


@pytest.mark.unit
def test_no_estimate_one_short_of_the_window_and_one_at_exactly_the_window() -> None:
    """Defects caught: the window guard's < as <=, and as < RATE_WINDOW - 1."""
    rule = _rule()
    answers = _feed(rule, _geometric(0.5, RATE_WINDOW, 1e-30))
    assert answers == [False] * (RATE_WINDOW - 1) + [True]


@pytest.mark.unit
@pytest.mark.filterwarnings("error")
@pytest.mark.parametrize("kind", ["flat", "growing", "zero", "nan"])
def test_a_stall_never_converges(kind: str) -> None:
    """Defects caught: the rho_hat range check removed; the step guard removed.

    A zero or NaN sits in the only full window. Without the step guard the
    range check still refuses it, but only after log(0) warns, which this
    test makes an error. A flat history's slope is zero only to rounding, so
    its estimate may be huge rather than inf. From rule version 6 a zero is an
    exact fixed point on the iteration it is the last step of (tested below);
    the later steps, with the zero inside their window, have no estimate.
    """
    n = RATE_WINDOW + 10
    steps = {
        "flat": np.full(n, 1e-12),
        "growing": _geometric(1.01, n, 1e-12),
    }.get(kind, _geometric(0.5, RATE_WINDOW, 1e-30))
    if kind in ("zero", "nan"):
        steps[-40] = 0.0 if kind == "zero" else np.nan
    rule = _rule()
    answers = _feed(rule, steps)
    if kind == "zero":
        assert answers[-40] is True
        answers = answers[-39:]
    assert not any(answers)
    assert kind == "flat" or rule.estimate_history[-1] == math.inf


@pytest.mark.unit
@pytest.mark.parametrize(("imbalance", "expected"), [(2e-10, False), (5e-11, True)])
def test_continuity_decides_once_the_estimate_is_met(
    imbalance: float, expected: bool
) -> None:
    """Defect caught: (b) dropped. The imbalance is asked for only under (a)."""
    calls: list[float] = []

    def worst() -> ImbalanceSummary:
        calls.append(imbalance)
        return _summary(imbalance)

    rule = _rule()
    steps = _geometric(0.5, RATE_WINDOW + 5, 1e-30)
    assert [rule.update(float(s), worst, **INNER) for s in steps][-1] is expected
    assert len(calls) == 6


@pytest.mark.unit
@pytest.mark.parametrize(("total", "expected"), [(1e-7, False), (2.5e-8, True)])
def test_summed_imbalance_decides_once_the_estimate_and_worst_cell_are_met(
    total: float, expected: bool
) -> None:
    """Defect caught: condition (c) dropped. Every cell is under 1e-10 in both.

    Over FLUX the sums are 2e-6 and 5e-7 against the tolerance 1e-6. A rule
    that did not divide by FLUX would pass both.
    """
    rule = _rule()
    steps = _geometric(0.5, RATE_WINDOW, 1e-30)
    assert [
        rule.update(float(s), lambda: _summary(5e-11, total), **INNER) for s in steps
    ][-1] is expected


@pytest.mark.unit
@pytest.mark.parametrize(
    ("signed", "expected"), [(2e-10, False), (5e-11, True), (-2e-10, False)]
)
def test_signed_domain_sum_decides_once_the_other_three_are_met(
    signed: float, expected: bool
) -> None:
    """Defects caught: condition (d) dropped; its absolute value dropped.

    Every cell is under 1e-10 and the absolute sum is 5e-7 of FLUX, so (a),
    (b) and (c) hold in all three. A net outflow and a net inflow of 2e-10
    fail criterion 6's domain-sum bound alike.
    """
    rule = _rule()
    steps = _geometric(0.5, RATE_WINDOW, 1e-30)
    summary = _summary(5e-11, 2.5e-8, signed)
    assert [rule.update(float(s), lambda: summary, **INNER) for s in steps][
        -1
    ] is expected


@pytest.mark.unit
def test_iteration_state_has_its_seven_fields_in_order() -> None:
    """The callback snapshot moved here from solver_ns.py with its fields unchanged.

    Defect caught: a field renamed, which every positional construction in
    the harness and the tests would still accept. The count field was renamed
    with the solve on 2026-10-06 (ECR-003 step 1); this pins the new name.
    """
    names = [field.name for field in dataclasses.fields(IterationState)]
    assert names == [
        "iteration",
        "residual",
        "pressure_iterations",
        "u",
        "v",
        "p",
        "pressure_products",
    ]
    u, v, p = np.zeros((2, 3)), np.ones((2, 3)), np.full((2, 3), 2.0)
    state = IterationState(4, 1e-3, 7, u, v, p, 8)
    assert (state.iteration, state.residual, state.pressure_iterations) == (4, 1e-3, 7)
    assert state.pressure_products == 8
    assert state.u is u and state.v is v and state.p is p
    # Frozen, and compared by identity only: the fields are arrays.
    with pytest.raises(dataclasses.FrozenInstanceError):
        state.iteration = 5  # type: ignore[misc]
    assert state != IterationState(4, 1e-3, 7, u, v, p, 8)


@pytest.mark.unit
def test_imbalance_summary_refuses_positional_readings() -> None:
    """Defect caught: kw_only removed; two readings could swap silently (test 28 S2)."""
    with pytest.raises(TypeError):
        ImbalanceSummary(5e-11, 2.5e-8, 1e-11)


@pytest.mark.unit
@pytest.mark.parametrize("position", [0, 1, 2, 3])
@pytest.mark.parametrize("bad", [0.0, -1.0, math.inf, math.nan, True])
def test_a_scale_or_tolerance_not_positive_and_finite_is_rejected(
    position: int, bad: float
) -> None:
    """Defect caught: constructor checks removed (zero, negative, NaN, inf, True)."""
    args = [SCALE, FLUX, 1e-6, 1e-10]
    args[position] = bad
    with pytest.raises(ValueError, match="must be positive and finite"):
        ErrorEstimateRule(*args, hold=1)


# ---------------------------------------------------------------------------
# Condition (e) and the rule's version (ADR-012 E, ECR-002 steps 6 and 7)
# ---------------------------------------------------------------------------

# A kinematic scale that is not 1, so a rule that forgot to divide by it fails.
NU_SCALE = 2.5e-3
# Air's kinematic viscosity on the Annex 20 room, and the room's median eddy
# viscosity over it on 216x72 (docs/reports/ecr002_val017_annex20.md, section
# 5.2): the scale (e) takes there since 2026-10-11, against the inlet's 2.22 nu.
NU_AIR = 15.3e-6
ROOM_SCALE = NU_AIR * (1.0 + 367.0)


def _rule_e() -> ErrorEstimateRule:
    """The rule at the default tolerances with condition (e) on."""
    return ErrorEstimateRule(SCALE, FLUX, 1e-6, 1e-10, viscosity_condition=True, hold=1)


def _feed_e(
    rule: ErrorEstimateRule,
    nu_steps: np.ndarray,
    nu_scales: np.ndarray | float,
) -> list[bool]:
    """Feed (e) a history beside velocity steps that meet (a) from the window's end."""
    scales = np.broadcast_to(np.asarray(nu_scales, dtype=float), nu_steps.shape)
    velocity = 1e-12 * 0.5 ** np.arange(nu_steps.size)
    return [
        rule.update(
            float(s),
            lambda: _summary(),
            viscosity_step=float(e),
            nu_scale=float(n),
            **INNER,
        )
        for s, e, n in zip(velocity, nu_steps, scales, strict=True)
    ]


def _first_stop(answers: list[bool]) -> int | None:
    """The index of the first True, or None when the history never stops."""
    return answers.index(True) if True in answers else None


@pytest.mark.unit
def test_the_version_is_the_rules() -> None:
    """6 with (e) and without it (prompt 121): the hold and the gates apply to both."""
    assert _rule().version == 6
    assert _rule_e().version == 6


@pytest.mark.unit
@pytest.mark.parametrize("rho", [0.5, 0.9, 0.999])
def test_condition_e_is_the_estimate_on_the_eddy_viscosity(rho: float) -> None:
    """step_nu rho / (1 - rho) / nu_scale, fitted over the window as (a) is."""
    rule = _rule_e()
    nu_steps = _geometric(rho, RATE_WINDOW + 20, 1e-9)
    for nu_step in nu_steps:
        rule.update(
            1e-12,
            lambda: _summary(),
            viscosity_step=float(nu_step),
            nu_scale=NU_SCALE,
            **INNER,
        )
    expected = 1e-9 * rho / (1.0 - rho) / NU_SCALE
    assert rule.viscosity_estimate_history[-1] == pytest.approx(expected, rel=1e-9)
    assert len(rule.viscosity_estimate_history) == RATE_WINDOW + 20
    assert math.isinf(rule.viscosity_estimate_history[RATE_WINDOW - 2])
    assert rule.viscosity_scale_history == [NU_SCALE] * (RATE_WINDOW + 20)


@pytest.mark.unit
def test_condition_e_holds_the_stop_until_the_viscosity_settles() -> None:
    """(a) to (d) met from the window's end; (e) decides the stop, then it stops.

    The velocity steps fall fast, the viscosity's slowly, so the stop is
    where (e)'s estimate first falls below the tolerance, and the imbalance
    is not asked for before that.
    """
    rule = _rule_e()
    n = 4 * RATE_WINDOW
    velocity = 1e-2 * 0.5 ** np.arange(n)
    viscosity = 1e-3 * 0.95 ** np.arange(n)
    asked = []

    def summary() -> ImbalanceSummary:
        asked.append(len(rule.estimate_history))
        return _summary()

    stops = [
        rule.update(
            float(s), summary, viscosity_step=float(e), nu_scale=NU_SCALE, **INNER
        )
        for s, e in zip(velocity, viscosity, strict=True)
    ]
    first = stops.index(True)
    nu_estimates = np.array(rule.viscosity_estimate_history)
    assert first == int(np.argmax(nu_estimates < 1e-6))
    assert np.array(rule.estimate_history)[RATE_WINDOW - 1 : first].max() < 1e-6
    assert asked[0] == first + 1
    without = _rule()
    assert _feed(without, velocity).index(True) == RATE_WINDOW - 1 < first


@pytest.mark.unit
def test_a_room_sized_scale_stops_where_one_165_times_smaller_does_not() -> None:
    """The Annex 20 shape: the same contracting history, two scales.

    The viscosity steps contract at 0.998 per outer iteration, the rate
    prompt 49's records show, from a size at which the room's scale (nu
    plus its median nu_t, 368 nu) is met inside the history. The inlet's
    scale is 165 times smaller, and contracting the estimate by 165 at that
    rate takes about 2,550 more iterations than the history holds. Defect
    caught: the scale not applied, or applied as a product.
    """
    n = 3 * RATE_WINDOW
    rho = 0.998
    # The room's estimate crosses the tolerance half way from 150 to 151.
    start = 1e-6 * ROOM_SCALE * (1.0 - rho) / rho / rho**150.5
    nu_steps = start * rho ** np.arange(n)
    room = _feed_e(_rule_e(), nu_steps, ROOM_SCALE)
    small_rule = _rule_e()
    small = _feed_e(small_rule, nu_steps, ROOM_SCALE / 165.0)
    assert _first_stop(room) == 151
    assert _first_stop(small) is None
    assert small_rule.viscosity_estimate_history[-1] == pytest.approx(
        165.0 * 1e-6 * rho ** (n - 1 - 150.5), rel=1e-6
    )


@pytest.mark.unit
def test_the_scale_is_the_median_of_the_fluid_cells() -> None:
    """nu plus the median of nu_t over FLUID cells, whatever the other cells hold.

    Defects caught: the maximum in place of the median; the median over
    every cell; nu left out.
    """
    nu_t = np.array(
        [
            [9e9, 9e9, 9e9, 9e9],
            [9e9, 1.0e-3, 2.0e-3, 9e9],
            [9e9, 4.0e-3, 8.0e-3, 9e9],
            [9e9, 3.0e-3, 9e9, 9e9],
        ]
    )
    fluid = nu_t < 1.0
    assert viscosity_scale(NU_AIR, nu_t, fluid) == NU_AIR + 3.0e-3


@pytest.mark.unit
def test_one_cells_overshoot_leaves_the_stop_unchanged() -> None:
    """One FLUID cell's nu_t raised a thousandfold moves neither the scale nor the stop.

    The overshoot is the stagnation anomaly ADR-012 E names. The history
    contracts at 0.95 and stops at outer iteration 301 under the field's
    scale; a scale a thousand times larger, which the field's maximum would
    give, stops 135 iterations sooner. Defect caught: the maximum in place
    of the median.
    """
    rng = np.random.default_rng(50)
    nu_t = rng.uniform(1e-3, 2e-3, size=(12, 20))
    fluid = np.zeros_like(nu_t, dtype=bool)
    fluid[1:-1, 1:-1] = True
    spiked = nu_t.copy()
    top = np.unravel_index(np.argmax(np.where(fluid, nu_t, 0.0)), nu_t.shape)
    spiked[top] *= 1000.0
    base, overshoot = (viscosity_scale(NU_AIR, f, fluid) for f in (nu_t, spiked))
    assert overshoot == base
    n = 4 * RATE_WINDOW
    start = 1e-6 * base * (0.05 / 0.95) / 0.95**300.5
    nu_steps = start * 0.95 ** np.arange(n)
    stop = _first_stop(_feed_e(_rule_e(), nu_steps, base))
    assert stop is not None and stop > RATE_WINDOW + 150
    assert _first_stop(_feed_e(_rule_e(), nu_steps, overshoot)) == stop
    largest = NU_AIR + float(spiked[fluid].max())
    sooner = _first_stop(_feed_e(_rule_e(), nu_steps, largest))
    assert sooner is not None and sooner < stop - 100


@pytest.mark.unit
def test_each_step_is_estimated_over_the_scale_passed_with_it() -> None:
    """The scale of the step at hand, not the first: the median moves with the iterate.

    The steps contract at 0.9 and the scale doubles at outer iteration 150;
    every estimate is the step's own over that step's scale. Defect caught:
    the first scale kept for the solve.
    """
    n = 2 * RATE_WINDOW
    nu_steps = _geometric(0.9, n, 1e-9)
    scales = np.where(np.arange(n) < 150, NU_SCALE, 2.0 * NU_SCALE)
    rule = _rule_e()
    _feed_e(rule, nu_steps, scales)
    estimates = np.array(rule.viscosity_estimate_history)[RATE_WINDOW - 1 :]
    expected = nu_steps[RATE_WINDOW - 1 :] * 9.0 / scales[RATE_WINDOW - 1 :]
    np.testing.assert_allclose(estimates, expected, rtol=1e-9)
    assert rule.viscosity_scale_history == list(scales)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("viscosity_step", "nu_scale"), [(None, None), (1e-6, None), (None, NU_SCALE)]
)
def test_condition_e_needs_the_step_and_its_scale(
    viscosity_step: float | None, nu_scale: float | None
) -> None:
    """Defect caught: (e) silently skipped when the step or the scale is missing."""
    with pytest.raises(ValueError, match="given exactly when the rule applies"):
        _rule_e().update(
            1e-3,
            lambda: _summary(),
            viscosity_step=viscosity_step,
            nu_scale=nu_scale,
            **INNER,
        )


@pytest.mark.unit
@pytest.mark.parametrize(
    ("viscosity_step", "nu_scale"), [(1e-6, NU_SCALE), (1e-6, None), (None, NU_SCALE)]
)
def test_a_laminar_rule_refuses_a_viscosity_step_or_scale(
    viscosity_step: float | None, nu_scale: float | None
) -> None:
    """Defect caught: a step or a scale fed to a rule without (e), silently ignored."""
    with pytest.raises(ValueError, match="given exactly when the rule applies"):
        _rule().update(
            1e-3,
            lambda: _summary(),
            viscosity_step=viscosity_step,
            nu_scale=nu_scale,
            **INNER,
        )


@pytest.mark.unit
@pytest.mark.parametrize("bad", [0.0, -1.0, math.inf, math.nan, True])
def test_a_nu_scale_not_positive_and_finite_is_rejected(bad: float) -> None:
    """Defect caught: per-step scale validation removed; the step recorded first."""
    rule = _rule_e()
    with pytest.raises(ValueError, match="nu_scale must be positive and finite"):
        rule.update(
            1e-3, lambda: _summary(), viscosity_step=1e-6, nu_scale=bad, **INNER
        )
    assert rule.estimate_history == []
    assert rule.viscosity_scale_history == []


@pytest.mark.unit
@pytest.mark.parametrize("bad", [1, "yes", None])
def test_viscosity_condition_must_be_a_bool(bad: object) -> None:
    """Defect caught: a truthy value turning (e) on, or a scale passed as the flag."""
    with pytest.raises(TypeError, match="viscosity_condition must be a bool"):
        ErrorEstimateRule(SCALE, FLUX, 1e-6, 1e-10, viscosity_condition=bad, hold=1)  # type: ignore[arg-type]


def _feed_both(
    rule: ErrorEstimateRule, velocity: np.ndarray, nu: np.ndarray
) -> list[bool]:
    """Feed velocity and viscosity steps together at NU_SCALE, readings all zero."""
    return [
        rule.update(
            float(s),
            lambda: _summary(),
            viscosity_step=float(e),
            nu_scale=NU_SCALE,
            **INNER,
        )
        for s, e in zip(velocity, nu, strict=True)
    ]


@pytest.mark.unit
@pytest.mark.parametrize("cut", [0, 37, RATE_WINDOW, RATE_WINDOW + 61])
def test_a_restored_window_answers_as_the_rule_it_came_from(cut: int) -> None:
    """A rule seeded with another's window gives its estimates and stops (ADR-014 D).

    Defects caught: the window returned newest first; the restore dropping
    the oldest steps; the viscosity window not restored; a restore that
    leaves the rule one step behind.
    """
    velocity = _geometric(0.95, RATE_WINDOW + 150, 1e-9)
    nu = _geometric(0.9, RATE_WINDOW + 150, 1e-12)
    whole, first = _rule_e(), _rule_e()
    whole_answers = _feed_both(whole, velocity, nu)
    first_answers = _feed_both(first, velocity[:cut], nu[:cut])
    steps, nu_steps = first.window()
    kept = slice(max(0, cut - RATE_WINDOW), cut)
    assert steps == tuple(float(s) for s in velocity[kept])
    assert nu_steps == tuple(float(e) for e in nu[kept])
    second = _rule_e()
    second.restore(steps, nu_steps)
    rest = _feed_both(second, velocity[cut:], nu[cut:])
    assert first_answers + rest == whole_answers
    assert True in whole_answers
    assert second.estimate_history == whole.estimate_history[cut:]
    assert second.viscosity_estimate_history == whole.viscosity_estimate_history[cut:]


@pytest.mark.unit
def test_a_laminar_window_has_no_viscosity_steps() -> None:
    """Defect caught: the viscosity window filled, or demanded, with (e) off."""
    rule = _rule()
    _feed(rule, _geometric(0.9, 5, 1e-6))
    steps, nu_steps = rule.window()
    assert len(steps) == 5 and nu_steps == ()
    fresh = _rule()
    fresh.restore(steps)
    assert fresh.window() == (steps, ())
    with pytest.raises(ValueError, match="viscosity_steps must hold 0 steps"):
        _rule().restore(steps, steps)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("steps", "nu_steps", "match"),
    [
        ((1e-6,) * (RATE_WINDOW + 1),) * 2 + ("more than RATE_WINDOW",),
        ((1e-6, -1e-7), (1e-9, 1e-9), "finite and non-negative"),
        ((1e-6, math.nan), (1e-9, 1e-9), "finite and non-negative"),
        ((1e-6, True), (1e-9, 1e-9), "must hold floats"),
        ((1e-6, 1e-7), (1e-9,), "viscosity_steps must hold 2 steps"),
        ((1e-6,), (), "viscosity_steps must hold 1 steps"),
    ],
)
def test_a_window_that_cannot_have_come_from_a_rule_is_refused(
    steps: tuple, nu_steps: tuple, match: str
) -> None:
    """Defects caught: an overlong, negative, NaN, bool or mismatched window passes."""
    with pytest.raises(ValueError, match=match):
        _rule_e().restore(steps, nu_steps)


@pytest.mark.unit
def test_restore_refuses_a_rule_that_has_taken_steps() -> None:
    """Defect caught: a restore appended after steps a solve already took."""
    rule = _rule()
    _feed(rule, _geometric(0.9, 3, 1e-6))
    with pytest.raises(ValueError, match="restore seeds a new rule"):
        rule.restore((1e-6,))


# ---------------------------------------------------------------------------
# Rule version 6 (prompt 121; AUD-05, AUD-07, AUD-20)


def _held_rule(hold: int, e: bool = False) -> ErrorEstimateRule:
    """The rule at the default tolerances with a hold of ``hold``."""
    return ErrorEstimateRule(SCALE, FLUX, 1e-6, 1e-10, viscosity_condition=e, hold=hold)


def _answers(
    rule: ErrorEstimateRule,
    steps: np.ndarray,
    worst: list[float] | None = None,
    capped: list[bool] | None = None,
    converged: list[bool] | None = None,
) -> list[bool]:
    """Feed steps with a worst cell, a cap and the solves' outcome per step."""
    n = steps.size
    worst = [0.0] * n if worst is None else worst
    capped = [False] * n if capped is None else capped
    converged = [True] * n if converged is None else converged
    return [
        rule.update(
            float(s),
            lambda w=w: _summary(w),
            pressure_capped=c,
            solves_converged=v,
        )
        for s, w, c, v in zip(steps, worst, capped, converged, strict=True)
    ]


@pytest.mark.unit
def test_a_last_step_of_exactly_zero_is_an_exact_fixed_point() -> None:
    """AUD-07: a step of exactly zero estimates zero error, at any window fill.

    Defects caught: the zero read as no estimate (inf, version 5's), so a solve
    that reached its fixed point could never stop; the zero test made on the
    window's first step, not its last; a zero inside the window, before a
    nonzero last step, read as convergence.
    """
    rule = _held_rule(1)
    assert rule.update(0.0, lambda: _summary(), **INNER) is True
    assert rule.estimate_history == [0.0]
    falling = _geometric(0.5, RATE_WINDOW - 1, 1e-3)
    late = _held_rule(1)
    assert _answers(late, np.append(falling, 0.0))[-1] is True
    assert late.estimate_history[-1] == 0.0
    early_zero = np.append(np.append(falling, 0.0), falling[-1])
    gap = _held_rule(1)
    gap_answers = _answers(gap, early_zero)
    assert gap_answers[-2] is True and gap_answers[-1] is False
    assert gap.estimate_history[-1] == math.inf
    first_zero = np.append(0.0, _geometric(0.5, RATE_WINDOW, 1e-3))
    assert _answers(_held_rule(1), first_zero)[-1] is False


@pytest.mark.unit
@pytest.mark.parametrize("hold", [2, 5, 10])
def test_the_stop_waits_for_hold_iterations_in_a_row(hold: int) -> None:
    """AUD-20: with every condition met from iteration k on, the stop is at k + hold - 1.

    Defects caught: the hold ignored (the stop at k); counted from one too many or
    too few; the count kept across a failing iteration instead of started again.
    """
    steps = _geometric(0.5, RATE_WINDOW + 30, 1e-30)
    once = _answers(_held_rule(1), steps)
    assert _held_rule(hold).hold == hold
    k = once.index(True)
    held = _answers(_held_rule(hold), steps)
    assert held.index(True) == k + hold - 1
    assert not any(held[: k + hold - 1])
    # A worst cell over its bound on one iteration of the hold starts it again.
    worst = [0.0] * steps.size
    worst[k + 1] = 1.0
    broken = _held_rule(hold)
    answers = _answers(broken, steps, worst=worst)
    assert answers.index(True) == k + 1 + hold


@pytest.mark.unit
@pytest.mark.parametrize("which", ["capped", "unconverged"])
def test_an_iteration_whose_own_solves_failed_neither_stops_nor_counts(
    which: str,
) -> None:
    """AUD-20: a capped correction, or k and eps solves that did not converge, block a stop.

    Version 5 checked neither under this rule. The imbalance is not formed for such
    an iteration, and the hold starts again after it.

    Defects caught: either gate dropped; the gate applied only to the imbalance and
    not to the hold's count; the imbalance formed for a capped iteration.
    """
    steps = _geometric(0.5, RATE_WINDOW + 30, 1e-30)
    calls: list[int] = []

    def counting() -> ImbalanceSummary:
        calls.append(1)
        return _summary()

    rule = _held_rule(1)
    for s in steps:
        flag = {"pressure_capped": True, "solves_converged": True}
        if which == "unconverged":
            flag = {"pressure_capped": False, "solves_converged": False}
        assert rule.update(float(s), counting, **flag) is False
    assert calls == [] and rule.held == 0
    # One such iteration inside a hold of three starts the count again.
    once = _answers(_held_rule(1), steps).index(True)
    flags = [False] * steps.size
    flags[once + 1] = True
    kwargs = (
        {"capped": flags}
        if which == "capped"
        else {"converged": [not f for f in flags]}
    )
    answers = _answers(_held_rule(3), steps, **kwargs)
    assert answers.index(True) == once + 1 + 3


@pytest.mark.unit
@pytest.mark.parametrize(
    ("hold", "error"),
    [(0, ValueError), (-3, ValueError), (True, TypeError), (2.0, TypeError)],
)
def test_a_hold_that_is_not_a_positive_int_is_refused(
    hold: object, error: type[Exception]
) -> None:
    """Defects caught: a hold of zero, a negative one, a bool or a float accepted."""
    with pytest.raises(error, match="hold must be"):
        ErrorEstimateRule(SCALE, FLUX, 1e-6, 1e-10, hold=hold)  # type: ignore[arg-type]


@pytest.mark.unit
@pytest.mark.parametrize("flag", ["pressure_capped", "solves_converged"])
def test_the_inner_solves_flags_must_be_bools(flag: str) -> None:
    """Defect caught: a 0 or 1 standing in for a bool (or a numpy bool) accepted silently."""
    flags = dict(INNER)
    flags[flag] = 1  # type: ignore[assignment]
    with pytest.raises(TypeError, match=f"{flag} must be a bool"):
        _rule().update(1e-3, lambda: _summary(), **flags)  # type: ignore[arg-type]


@pytest.mark.unit
@pytest.mark.parametrize("cut", [3, 6])
def test_a_restored_hold_continues_where_the_solve_stood(cut: int) -> None:
    """ADR-014 D: a checkpoint taken during the hold resumes it, bit for bit.

    Defects caught: the count not restored (the resumed solve stops late); the
    count restored but the window not; a count at or past the hold accepted.
    """
    steps = _geometric(0.5, RATE_WINDOW + 30, 1e-30)
    k = _answers(_held_rule(1), steps).index(True)
    split = k + cut
    whole = _answers(_held_rule(10), steps)
    first = _held_rule(10)
    head = _answers(first, steps[:split])
    assert first.held == cut
    window, _ = first.window()
    second = _held_rule(10)
    second.restore(window, (), first.held)
    assert head + _answers(second, steps[split:]) == whole
    for bad in (10, 11, -1):
        with pytest.raises(ValueError, match="held must be from 0 to 9"):
            _held_rule(10).restore(window, (), bad)
    with pytest.raises(ValueError, match="at most the 2 steps"):
        _held_rule(10).restore((1e-3, 1e-4), (), 3)
    with pytest.raises(ValueError, match="held must be an int"):
        _held_rule(10).restore(window, (), True)  # type: ignore[arg-type]


@pytest.mark.unit
def test_the_scale_is_the_median_of_the_live_cells() -> None:
    """AUD-05: (e)'s scale reads the mask it is given, the live cells from version 6.

    Defect caught: the scale read over FLUID cells alone, leaving out the ring of
    air cells along the domain's edges (the solver hands in ``cell_type != SOLID``).
    """
    nu_t = np.array([[9.0, 9.0, 9.0], [9.0, 1.0, 9.0], [9.0, 9.0, 9.0]])
    live = np.ones_like(nu_t, dtype=bool)
    fluid = np.zeros_like(live)
    fluid[1, 1] = True
    assert viscosity_scale(0.5, nu_t, live) == 0.5 + 9.0
    assert viscosity_scale(0.5, nu_t, fluid) == 0.5 + 1.0
