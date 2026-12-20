"""Tests for the particle physics module.

Unit tests verify correct types, edge cases, and monotonicity of
transport properties across size classes. Validation tests verify
computed values against hand-calculated analytical solutions.
"""

import json
import math
from pathlib import Path

import numpy as np
import pytest
import yaml

from src.config import SimConfig
from src.particles import (
    TRACER_TAU_PLUS,
    ParticlePhysics,
    lai_nazaroff_integral,
)

ROOT = Path(__file__).resolve().parents[1]
# Lai and Nazaroff's (2000) figure 4, read off the page by
# docs/reports/probe121/digitize_fig4.py (the paper is not committed).
FIGURE_4 = ROOT / "docs" / "reports" / "probe121" / "records" / "fig4_digitized.json"
# A friction velocity for the unit tests: 1 cm/s, the paper's typical indoor one.
U_STAR = 0.01

# Standard conditions matching the analytical reference calculations
_STANDARD_CONFIG: dict = {
    "domain": {"width": 4.0, "height": 3.0, "nx": 80, "ny": 60},
    "fluid": {"density": 1.2, "viscosity": 1.81e-5, "temperature": 293.0},
    "particles": {
        "density": 1000.0,
        "sizes": [0.1e-6, 0.3e-6, 0.5e-6, 1.0e-6, 5.0e-6],
        "mean_free_path": 67.0e-9,
        "hepa_reference": {
            "diameters": [0.1e-6, 0.3e-6, 0.5e-6, 1.0e-6, 5.0e-6],
            "efficiencies": [0.99999, 0.99970, 0.99990, 0.99999, 0.99999],
        },
    },
    "solver": {
        "dt": 0.01,
        "t_end": 60.0,
        "output_interval": 10,
        "convergence_tol": 1.0e-6,
        "max_simple_iter": 500,
        "alpha_velocity": 0.7,
        "alpha_pressure": 0.3,
        "max_pressure_iter": 5000,
        "pressure_rtol": 1.0e-8,
    },
    "boundaries": {
        "supply": {
            "type": "velocity_inlet",
            "location": "top",
            "x_start": 0.5,
            "x_end": 3.5,
            "velocity": 0.45,
        },
    },
    "obstacles": [],
    "sensors": [{"name": "center", "x": 2.0, "y": 1.5}],
    "thresholds": {"0.5e-6": 3520.0},
}


def _make_config(tmp_path, overrides: dict | None = None) -> SimConfig:
    """Write a YAML config and return a loaded SimConfig.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Pytest tmp_path fixture directory.
    overrides : dict or None
        Keys to replace in the base config dict before writing.

    Returns
    -------
    SimConfig
        Loaded and validated configuration.
    """
    base = {k: v for k, v in _STANDARD_CONFIG.items()}
    if overrides:
        for key, val in overrides.items():
            base[key] = val
    path = tmp_path / "config.yaml"
    path.write_text(yaml.dump(base, default_flow_style=False), encoding="utf-8")
    return SimConfig(str(path))


@pytest.fixture()
def physics(tmp_path) -> ParticlePhysics:
    """Create a ParticlePhysics instance with standard conditions."""
    config = _make_config(tmp_path)
    return ParticlePhysics(config)


# ---------------------------------------------------------------------------
# Unit tests
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestParticlePhysicsUnit:
    """Unit tests for ParticlePhysics methods."""

    def test_n_classes(self, physics: ParticlePhysics) -> None:
        """ParticlePhysics reports the correct number of size classes."""
        assert physics.n_classes == 5

    def test_particle_sizes_returns_copy(self, physics: ParticlePhysics) -> None:
        """particle_sizes property returns a copy, not the internal list."""
        sizes = physics.particle_sizes
        sizes[0] = 999.0
        assert physics.particle_sizes[0] != 999.0

    def test_cunningham_returns_float(self, physics: ParticlePhysics) -> None:
        """cunningham_correction returns a float for each size class."""
        for k in range(physics.n_classes):
            assert isinstance(physics.cunningham_correction(k), float)

    def test_settling_returns_float(self, physics: ParticlePhysics) -> None:
        """settling_velocity returns a float for each size class."""
        for k in range(physics.n_classes):
            assert isinstance(physics.settling_velocity(k), float)

    def test_diffusion_returns_float(self, physics: ParticlePhysics) -> None:
        """diffusion_coeff returns a float for each size class."""
        for k in range(physics.n_classes):
            assert isinstance(physics.diffusion_coeff(k), float)

    def test_all_cunningham_positive(self, physics: ParticlePhysics) -> None:
        """Cunningham correction is >= 1.0 for all size classes."""
        for k in range(physics.n_classes):
            assert physics.cunningham_correction(k) >= 1.0

    def test_all_settling_positive(self, physics: ParticlePhysics) -> None:
        """Settling velocity is positive for all size classes."""
        for k in range(physics.n_classes):
            assert physics.settling_velocity(k) > 0.0

    def test_all_diffusion_positive(self, physics: ParticlePhysics) -> None:
        """Diffusion coefficient is positive for all size classes."""
        for k in range(physics.n_classes):
            assert physics.diffusion_coeff(k) > 0.0

    def test_settling_increases_with_size(self, physics: ParticlePhysics) -> None:
        """Settling velocity increases monotonically with particle size."""
        velocities = [physics.settling_velocity(k) for k in range(physics.n_classes)]
        for i in range(len(velocities) - 1):
            assert velocities[i] < velocities[i + 1]

    def test_diffusion_decreases_with_size(self, physics: ParticlePhysics) -> None:
        """Diffusion coefficient decreases monotonically with particle size."""
        coefficients = [physics.diffusion_coeff(k) for k in range(physics.n_classes)]
        for i in range(len(coefficients) - 1):
            assert coefficients[i] > coefficients[i + 1]

    def test_cunningham_decreases_with_size(self, physics: ParticlePhysics) -> None:
        """Cunningham correction decreases toward 1.0 for larger particles."""
        corrections = [
            physics.cunningham_correction(k) for k in range(physics.n_classes)
        ]
        for i in range(len(corrections) - 1):
            assert corrections[i] > corrections[i + 1]

    def test_invalid_size_class_raises(self, physics: ParticlePhysics) -> None:
        """Out-of-range size class index raises IndexError."""
        with pytest.raises(IndexError):
            physics.settling_velocity(-1)
        with pytest.raises(IndexError):
            physics.settling_velocity(5)

    @pytest.mark.parametrize("value", [True, False, np.True_, np.False_])
    def test_bool_size_class_is_refused_by_every_method(
        self, physics: ParticlePhysics, value: object
    ) -> None:
        """A bool is not a class index: ``True`` would silently read as class 1.

        Issue 51 D1. Every public method takes the index, so each is tried;
        the range check alone accepted 0 and 1 as bools. A plain integer
        and a NumPy integer are still accepted.
        """
        calls = [
            physics.cunningham_correction,
            physics.settling_velocity,
            physics.diffusion_coeff,
            physics.hepa_efficiency,
            lambda k: physics.deposition_velocity(k, "floor", np.array([U_STAR])),
            lambda k: physics.tau_plus(k, np.array([U_STAR])),
        ]
        for call in calls:
            with pytest.raises(TypeError, match="size_class must be an int"):
                call(value)
        assert physics.settling_velocity(np.int64(1)) == physics.settling_velocity(1)

    def test_gravity_orders_the_three_orientations(
        self, physics: ParticlePhysics
    ) -> None:
        """REQ-T09 as amended: upward above vertical above downward, at every class.

        Settling assists deposition onto a floor and opposes it under a ceiling
        (Lai and Nazaroff, eqs. 16a and 16b), so a ceiling is below a wall,
        where gravity acts along the surface. Defects caught: the orientations
        swapped; the ceiling given the floor's settling (the film's error the
        audit found, AUD-04).
        """
        u = np.array([0.003, 0.01, 0.03, 0.2])
        for k in range(physics.n_classes):
            up = physics.deposition_velocity(k, "floor", u)
            side = physics.deposition_velocity(k, "wall", u)
            down = physics.deposition_velocity(k, "ceiling", u)
            assert np.all(up > side) and np.all(side > down) and np.all(down >= 0.0)
            assert np.all(up >= physics.settling_velocity(k))

    def test_deposition_rises_with_the_friction_velocity(
        self, physics: ParticlePhysics
    ) -> None:
        """Turbulent transport through the boundary layer grows with u*, at every face.

        Defect caught: the friction velocity not read (the film's constant
        velocity, decoupled from the flow).
        """
        u = np.geomspace(1e-3, 0.3, 12)
        for k in range(physics.n_classes):
            for surface in ("floor", "wall", "ceiling"):
                v = physics.deposition_velocity(k, surface, u)
                # Non-decreasing: a floor's is v_s itself where settling
                # dominates (5 um at every u* here, the others while u* is small).
                assert np.all(np.diff(v) >= 0.0), (k, surface)
                assert surface == "floor" or v[-1] > v[0], (k, surface)

    def test_the_still_air_limits(self, physics: ParticlePhysics) -> None:
        """At u* = 0: a wall and a ceiling take nothing, a floor the settling velocity.

        The forms are written with expm1, so the limit is reached with no
        division by zero (Lai and Nazaroff, Table 2, as u* goes to zero).
        """
        zero = np.zeros(3)
        for k in range(physics.n_classes):
            assert np.all(physics.deposition_velocity(k, "wall", zero) == 0.0)
            assert np.all(physics.deposition_velocity(k, "ceiling", zero) == 0.0)
            floor = physics.deposition_velocity(k, "floor", zero)
            assert np.all(floor == physics.settling_velocity(k))

    @pytest.mark.parametrize(
        ("surface", "friction", "match"),
        [
            ("diagonal", [0.01], "surface must be one of"),
            ("wall", [-0.01], "finite and non-negative"),
            ("wall", [math.nan], "finite and non-negative"),
            ("floor", [math.inf], "finite and non-negative"),
            ("wall", [200.0], "beyond the viscous sublayer"),
        ],
    )
    def test_deposition_refuses_what_the_model_cannot_take(
        self, physics: ParticlePhysics, surface: str, friction: list, match: str
    ) -> None:
        """An unknown surface, a negative or non-finite u*, an r+ past the sublayer."""
        with pytest.raises(ValueError, match=match):
            physics.deposition_velocity(4, surface, np.array(friction))

    def test_tau_plus_is_equation_12(self, physics: ParticlePhysics) -> None:
        """tau+ = C_c rho_p d^2 / (18 mu) u*^2 / nu, by hand, and the 5 um class crosses 0.1.

        At the product's highest wall friction (about 0.2 m/s, AUD-18) the
        5 um class is past the tracer limit and the others are below it.
        """
        u = np.array([0.2])
        for k, d in enumerate(physics.particle_sizes):
            c_c = physics.cunningham_correction(k)
            hand = c_c * 1000.0 * d**2 / (18.0 * 1.81e-5) * 0.04 / (1.81e-5 / 1.2)
            assert physics.tau_plus(k, u)[0] == pytest.approx(hand, rel=1e-12)
        assert physics.tau_plus(4, u)[0] > TRACER_TAU_PLUS
        assert physics.tau_plus(3, u)[0] < TRACER_TAU_PLUS

    def test_hepa_efficiency_range(self, physics: ParticlePhysics) -> None:
        """HEPA efficiency is in [0, 1] for all size classes."""
        for k in range(physics.n_classes):
            eff = physics.hepa_efficiency(k)
            assert 0.0 <= eff <= 1.0

    def test_hepa_minimum_at_mpps(self, physics: ParticlePhysics) -> None:
        """HEPA efficiency is lowest at 0.3 um (most penetrating particle size)."""
        eff_mpps = physics.hepa_efficiency(1)  # 0.3 um
        for k in range(physics.n_classes):
            assert physics.hepa_efficiency(k) >= eff_mpps

    def test_hepa_interpolation_intermediate_diameter(self, tmp_path) -> None:
        """HEPA efficiency at 0.2 um falls between the 0.1 um and 0.3 um values."""
        config = _make_config(
            tmp_path,
            overrides={
                "particles": {
                    **_STANDARD_CONFIG["particles"],
                    "sizes": [0.2e-6],
                },
            },
        )
        pp = ParticlePhysics(config)
        eff = pp.hepa_efficiency(0)
        # 0.2 um sits between 0.1 um (0.99999) and 0.3 um (0.99970)
        assert 0.99970 < eff < 0.99999

    def test_hepa_clamp_below_smallest_reference(self, tmp_path) -> None:
        """HEPA efficiency at or below 0.1 um returns the 0.1 um reference value."""
        config = _make_config(
            tmp_path,
            overrides={
                "particles": {
                    **_STANDARD_CONFIG["particles"],
                    "sizes": [0.05e-6],
                },
            },
        )
        pp = ParticlePhysics(config)
        assert pp.hepa_efficiency(0) == 0.99999

    def test_hepa_clamp_above_largest_reference(self, tmp_path) -> None:
        """HEPA efficiency above 5.0 um returns the 5.0 um reference value."""
        config = _make_config(
            tmp_path,
            overrides={
                "particles": {
                    **_STANDARD_CONFIG["particles"],
                    "sizes": [10.0e-6],
                },
            },
        )
        pp = ParticlePhysics(config)
        assert pp.hepa_efficiency(0) == 0.99999

    def test_hepa_efficiency_refuses_a_diameter_that_orders_against_nothing(
        self, tmp_path
    ) -> None:
        """A NaN diameter raises instead of returning None from a float method.

        No finite diameter between the reference's ends can miss every
        interval (a list that starts below it and ends above it has a step
        across it), and the loader rejects a NaN size, so the only way to
        reach the guard is to corrupt the stored size. The comparisons with
        the reference are all false for NaN, which is what the guard is for.
        """
        config = _make_config(
            tmp_path,
            overrides={
                "particles": {**_STANDARD_CONFIG["particles"], "sizes": [0.2e-6]}
            },
        )
        pp = ParticlePhysics(config)
        pp._particle_sizes[0] = float("nan")
        with pytest.raises(RuntimeError, match="failed to find enclosing interval"):
            pp.hepa_efficiency(0)


# ---------------------------------------------------------------------------
# Validation tests
# ---------------------------------------------------------------------------

# Hand-calculated reference values at standard conditions:
# T=293K, rho_p=1000 kg/m^3, mu=1.81e-5 Pa*s, lambda=67e-9 m
# k_B=1.380649e-23 J/K, g=9.80665 m/s^2

REFERENCE_CUNNINGHAM: list[float] = [
    2.9202400543e00,  # 0.1 um
    1.5766834242e00,  # 0.3 um
    1.3386446537e00,  # 0.5 um
    1.1684525902e00,  # 1.0 um
    1.0336876000e00,  # 5.0 um
]

# From prompt 121 the settling velocity is the particle's weight less the air
# it displaces, (rho_p - rho_f) = 998.8 kg/m^3 at the test's air density of 1.2
# (AUD-30): each value is the earlier rho_p-only hand value times 0.9988.
REFERENCE_SETTLING: list[float] = [
    8.7794373239e-07,  # 0.1 um
    4.2661403653e-06,  # 0.3 um
    1.0061284875e-05,  # 0.5 um
    3.5128469204e-05,  # 1.0 um
    7.7692204477e-04,  # 5.0 um
]

REFERENCE_DIFFUSION: list[float] = [
    6.9249996253e-10,  # 0.1 um
    1.2463053172e-10,  # 0.3 um
    6.3488710195e-11,  # 0.5 um
    2.7708454096e-11,  # 1.0 um
    4.9025327437e-12,  # 5.0 um
]


@pytest.mark.validation
class TestSettlingVelocityValidation:
    """VAL-005: Stokes settling velocity < 0.1% error vs analytical."""

    @pytest.mark.parametrize(
        ("size_class", "expected"),
        list(enumerate(REFERENCE_SETTLING)),
        ids=["0.1um", "0.3um", "0.5um", "1.0um", "5.0um"],
    )
    def test_settling_velocity(
        self,
        physics: ParticlePhysics,
        size_class: int,
        expected: float,
    ) -> None:
        """VAL-005: Settling velocity matches analytical value within 0.1%."""
        computed = physics.settling_velocity(size_class)
        relative_error = abs(computed - expected) / expected
        assert relative_error < 1e-3, (
            f"Size class {size_class}: relative error {relative_error:.2e} "
            f"exceeds 0.1% (computed={computed:.6e}, expected={expected:.6e})"
        )


@pytest.mark.validation
class TestDiffusionCoefficientValidation:
    """VAL-006: Brownian diffusion coefficient < 0.1% error vs analytical."""

    @pytest.mark.parametrize(
        ("size_class", "expected"),
        list(enumerate(REFERENCE_DIFFUSION)),
        ids=["0.1um", "0.3um", "0.5um", "1.0um", "5.0um"],
    )
    def test_diffusion_coeff(
        self,
        physics: ParticlePhysics,
        size_class: int,
        expected: float,
    ) -> None:
        """VAL-006: Diffusion coefficient matches analytical value within 0.1%."""
        computed = physics.diffusion_coeff(size_class)
        relative_error = abs(computed - expected) / expected
        assert relative_error < 1e-3, (
            f"Size class {size_class}: relative error {relative_error:.2e} "
            f"exceeds 0.1% (computed={computed:.6e}, expected={expected:.6e})"
        )


def _table2(d_p: float, u_star: float, surface: str) -> float:
    """Lai and Nazaroff's (2000) Table 2 at the test's air, written here anew, m/s.

    A scalar evaluation of the paper's printed forms with the test's own
    physical constants, apart from ``src.particles``: Sc = nu / D, r+ = d_p
    u* / (2 nu), I = 3.64 Sc^(2/3) (a - b) + 39, and the three velocities.
    """
    mu, rho, t, lam = 1.81e-5, 1.2, 293.0, 67.0e-9
    nu = mu / rho
    c_c = 1.0 + 2.0 * lam / d_p * (1.257 + 0.4 * math.exp(-1.1 * d_p / (2.0 * lam)))
    diffusion = 1.380649e-23 * t * c_c / (3.0 * math.pi * mu * d_p)
    v_s = (1000.0 - rho) * d_p**2 * 9.80665 * c_c / (18.0 * mu)
    sc = nu / diffusion
    s3 = sc ** (-1.0 / 3.0)
    r = d_p * u_star / (2.0 * nu)
    a = 0.5 * math.log((10.92 * s3 + 4.3) ** 3 / (1.0 / sc + 0.0609)) + math.sqrt(
        3.0
    ) * math.atan((8.6 - 10.92 * s3) / (math.sqrt(3.0) * 10.92 * s3))
    b = 0.5 * math.log(
        (10.92 * s3 + r) ** 3 / (1.0 / sc + 7.669e-4 * r**3)
    ) + math.sqrt(3.0) * math.atan(
        (2.0 * r - 10.92 * s3) / (math.sqrt(3.0) * 10.92 * s3)
    )
    integral = 3.64 * sc ** (2.0 / 3.0) * (a - b) + 39.0
    if surface == "wall":
        return u_star / integral
    x = v_s * integral / u_star
    if surface == "floor":
        return v_s / (1.0 - math.exp(-x))
    # Beyond exp's range the velocity is zero to double precision.
    return v_s / (math.exp(x) - 1.0) if x < 700.0 else 0.0


@pytest.mark.validation
class TestDepositionVelocityValidation:
    """VAL-010 (amended, prompt 121): the deposition velocity within 0.1% of Table 2's forms.

    Each class at three friction velocities and the three orientations,
    against ``_table2``, the paper's printed forms evaluated here with the
    test's own constants. Defects caught: an orientation's form swapped or
    signed wrongly, r+ with the diameter for the radius, the Schmidt number
    inverted, a Table 2 constant mistyped.
    """

    @pytest.mark.parametrize("u_star", [0.003, 0.01, 0.2])
    @pytest.mark.parametrize("surface", ["floor", "wall", "ceiling"])
    def test_each_class_and_orientation_is_table_2s(
        self, physics: ParticlePhysics, surface: str, u_star: float
    ) -> None:
        for k, d in enumerate(physics.particle_sizes):
            expected = _table2(d, u_star, surface)
            computed = float(
                physics.deposition_velocity(k, surface, np.array([u_star]))[0]
            )
            if expected < 1e-300:
                assert computed < 1e-300, (k, surface, u_star)
                continue
            relative_error = abs(computed - expected) / expected
            assert relative_error < 1e-3, (
                f"class {k}, {surface}, u* {u_star}: relative error "
                f"{relative_error:.2e} (computed {computed:.6e}, expected {expected:.6e})"
            )


def _equation_11(schmidt: float, r_plus: float) -> float:
    """The integral of Lai and Nazaroff's equation 11 with their eqs. 13a to 13c, by quadrature.

    1 / (nu_t / nu + 1 / Sc) from r+ to 30, the Brownian diffusivity kept in
    every layer, by the trapezoid rule on 400,001 points spaced evenly in
    ln y+: the numerical integration Table 2's closed form stands in for.
    """
    y = np.geomspace(max(r_plus, 1e-6), 30.0, 400_001)
    eddy = np.where(
        y <= 4.3,
        7.669e-4 * y**3,
        np.where(y <= 12.5, 1.0e-3 * y**2.8214, 1.07e-2 * y**1.8895),
    )
    f = 1.0 / (eddy + 1.0 / schmidt)
    return float(np.sum(0.5 * (f[1:] + f[:-1]) * np.diff(y)))


@pytest.mark.validation
class TestLaiNazaroffValidation:
    """VAL-025: deposition against Lai and Nazaroff's (2000) model curves.

    Inside the paper's range (u* 0.3 to 3 cm/s, particle density 1.0 g/cm^3,
    figure 4) against the curves read off the figure
    (``docs/reports/probe121/records/fig4_digitized.json``); above it, to the
    product's largest friction velocity, 0.28 m/s (prompt 122), the closed form
    against a numerical integration of equation 11 alone, the product range
    being an extrapolation of the paper's. Each within 10%, over 0.1 to 5 um
    where the figure shows a curve.
    """

    @pytest.fixture()
    def figure(self, tmp_path) -> tuple[dict, ParticlePhysics]:
        document = json.loads(FIGURE_4.read_text(encoding="utf-8"))
        sizes = sorted({p["diameter_um"] * 1e-6 for p in document["points"]})
        config = _make_config(
            tmp_path,
            overrides={
                "particles": {
                    **_STANDARD_CONFIG["particles"],
                    "sizes": sizes,
                    "hepa_reference": {
                        "diameters": [1e-9, 1e-4],
                        "efficiencies": [0.9, 0.9],
                    },
                },
            },
        )
        return document, ParticlePhysics(config)

    def test_within_ten_percent_of_figure_4(
        self, figure: tuple[dict, ParticlePhysics]
    ) -> None:
        document, physics = figure
        sizes = physics.particle_sizes
        assert document["conditions"]["particle_density_kg_m3"] == 1000.0
        seen = set()
        worst = 0.0
        for point in document["points"]:
            k = sizes.index(point["diameter_um"] * 1e-6)
            model = 100.0 * float(
                physics.deposition_velocity(
                    k,
                    {"vertical": "wall", "upward": "floor", "downward": "ceiling"}[
                        point["surface"]
                    ],
                    np.array([point["u_star_m_s"]]),
                )[0]
            )
            ratio = point["deposition_cm_s"] / model
            worst = max(worst, abs(ratio - 1.0))
            assert 0.9 <= ratio <= 1.1, point
            seen.add(point["surface"])
            if 0.1 <= point["diameter_um"] <= 5.0:
                seen.add(f"{point['surface']} in range")
        assert seen >= {
            "vertical",
            "upward",
            "downward",
            "vertical in range",
            "upward in range",
            "downward in range",
        }
        assert len(document["points"]) >= 40

    @pytest.mark.parametrize("u_star", [0.003, 0.01, 0.03, 0.1, 0.2, 0.28])
    def test_the_closed_form_is_equation_11_over_the_product_range(
        self, physics: ParticlePhysics, u_star: float
    ) -> None:
        nu = 1.81e-5 / 1.2
        for k, d in enumerate(physics.particle_sizes):
            schmidt = nu / physics.diffusion_coeff(k)
            r = d * u_star / (2.0 * nu)
            closed = float(lai_nazaroff_integral(schmidt, np.array([r]))[0])
            assert closed == pytest.approx(_equation_11(schmidt, r), rel=0.1), (
                k,
                u_star,
            )


@pytest.mark.validation
class TestHepaEfficiencyValidation:
    """VAL-011: HEPA interpolation < 0.1% error vs algebraic reference.

    At 0.2 um, the expected efficiency is computed by log-space linear
    interpolation between the 0.1 um (0.99999) and 0.3 um (0.99970)
    reference points.
    """

    def test_hepa_interpolation_accuracy(self, tmp_path) -> None:
        """HEPA efficiency at 0.2 um matches hand-calculated value within 0.1%."""
        config = _make_config(
            tmp_path,
            overrides={
                "particles": {
                    **_STANDARD_CONFIG["particles"],
                    "sizes": [0.2e-6],
                },
            },
        )
        pp = ParticlePhysics(config)
        computed = pp.hepa_efficiency(0)
        expected = 9.9980703037e-01
        relative_error = abs(computed - expected) / expected
        assert relative_error < 1e-3, (
            f"Relative error {relative_error:.2e} exceeds 0.1% "
            f"(computed={computed:.10e}, expected={expected:.10e})"
        )


@pytest.mark.unit
class TestCunninghamCorrectionValidation:
    """Cunningham correction factor verification against analytical values."""

    @pytest.mark.parametrize(
        ("size_class", "expected"),
        list(enumerate(REFERENCE_CUNNINGHAM)),
        ids=["0.1um", "0.3um", "0.5um", "1.0um", "5.0um"],
    )
    def test_cunningham_correction(
        self,
        physics: ParticlePhysics,
        size_class: int,
        expected: float,
    ) -> None:
        """Cunningham correction matches analytical value within 0.1%."""
        computed = physics.cunningham_correction(size_class)
        relative_error = abs(computed - expected) / expected
        assert relative_error < 1e-3, (
            f"Size class {size_class}: relative error {relative_error:.2e} "
            f"exceeds 0.1% (computed={computed:.6e}, expected={expected:.6e})"
        )
