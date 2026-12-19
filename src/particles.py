"""Size-dependent particle transport properties for clean room simulation.

Computes Cunningham slip correction, Stokes settling velocity, Brownian
diffusion coefficient, deposition velocity, and HEPA filter efficiency
for each of five particle size classes spanning the range from
diffusion-dominated (0.1 um) to settling-dominated (5.0 um).

Deposition (prompt 121, audit AUD-04; REQ-T09 as amended 2026-12-19). Each wall
face's deposition velocity is Lai and Nazaroff's (2000, J. Aerosol Sci. 31:463)
three-layer model at the face's friction velocity and orientation: Brownian and
turbulent diffusion through the concentration boundary layer, the particle eddy
diffusivity the fluid's (their section 2.2), the eddy viscosity their DNS fit
(equations 13a to 13c), the integral of equation 11 in the closed form of their
Table 2 (good to 1% above 0.01 um), and gravity assisting deposition onto
upward-facing surfaces and opposing it under downward-facing ones (equations 16a
and 16b). It retires the fixed 1 mm film of earlier versions, which ignored the
flow and gave a ceiling a deposition that gravity forbids.

The friction velocity a face reads is u_k = C_mu^(1/4) k_P^(1/2) of the air cell
beside it, the wall treatment's own velocity scale (``solver_staggered.wall_friction``),
not sqrt(tau_w / rho): u_k stays finite where the mean slip vanishes, as at a
stagnation point, where tau_w and with it the paper's u* fall to zero although the
air is turbulent. The paper itself proposes a fluctuation scale where no flow
direction prevails (its section 3); this is that choice, made here (Alex,
2026-12-19).

Particles are tracers here: no turbophoresis and no eddy impaction. Lai and
Nazaroff take the particle eddy diffusivity equal to the fluid's for a
dimensionless relaxation time tau+ below about 0.1 (their section 2.2), and the
5 um class exceeds that near the product's highest-shear walls; Lai (2006) shows
the model underpredicting 7 um deposition by about ten times. ``tau_plus`` gives
the number (ADR-011, the known limits).
"""

import math

import numpy as np

from src.config import SimConfig
from src.constants import BOLTZMANN_CONSTANT, GRAVITY

# Cunningham correction empirical coefficients (Allen and Raabe, 1985)
_CUNNINGHAM_A1: float = 1.257
_CUNNINGHAM_A2: float = 0.4
_CUNNINGHAM_A3: float = 1.1

# The numbers of Lai and Nazaroff's Table 2, the closed form of the integral of
# their equation 11 with the eddy viscosity of equations 13a to 13c: the fit's
# coefficients and breaks, and the outer limit y+ = 30. Part of the model's
# definition (REQ-C01), not values a case sets.
_LN_SCALE: float = 10.92  # 7.669e-4^(-1/3), the viscous sublayer fit's length
_LN_SUBLAYER: float = 4.3  # y+ where equation 13a ends
_LN_SUBLAYER_TERM: float = 0.0609  # 7.669e-4 * 4.3^3
_LN_COEFFICIENT: float = 7.669e-4  # equation 13a
_LN_FACTOR: float = 3.64  # 10.92 / 3, as Table 2 prints it
_LN_OUTER: float = 39.0  # the outer two layers' integral, 4.3 <= y+ <= 30
# Lai and Nazaroff's section 2.2: the particle eddy diffusivity is the fluid's
# for a dimensionless relaxation time below about this.
TRACER_TAU_PLUS: float = 0.1

# The surface names deposition_velocity takes, by orientation.
UPWARD = "floor"
DOWNWARD = "ceiling"
VERTICAL = "wall"


def lai_nazaroff_integral(schmidt: float, r_plus: np.ndarray) -> np.ndarray:
    """Lai and Nazaroff's integral I of equation 11, by Table 2's closed form.

    Parameters
    ----------
    schmidt : float
        Sc = nu / D, the class's Schmidt number, positive.
    r_plus : np.ndarray
        r+ = d_p u* / (2 nu), the particle's radius in wall units, at least 0
        and below the sublayer's 4.3 (Table 2's form needs r+ inside it).

    Returns
    -------
    np.ndarray
        I = 3.64 Sc^(2/3) (a - b) + 39, dimensionless, the shape of ``r_plus``.

    Notes
    -----
    From Table 2 of Lai and Nazaroff (2000)::

        a = 1/2 ln[(10.92 Sc^(-1/3) + 4.3)^3 / (Sc^(-1) + 0.0609)]
            + sqrt(3) atan[(8.6 - 10.92 Sc^(-1/3)) / (sqrt(3) 10.92 Sc^(-1/3))]
        b = 1/2 ln[(10.92 Sc^(-1/3) + r+)^3 / (Sc^(-1) + 7.669e-4 r+^3)]
            + sqrt(3) atan[(2 r+ - 10.92 Sc^(-1/3)) / (sqrt(3) 10.92 Sc^(-1/3))]

    The outer two layers (equations 13b and 13c) are integrated with the
    Brownian diffusivity neglected, which Table 2's note bounds at 1% above
    0.01 um; the inner layer (13a) exactly.
    """
    r = np.asarray(r_plus, dtype=np.float64)
    third = schmidt ** (-1.0 / 3.0)
    scale = _LN_SCALE * third
    root3 = math.sqrt(3.0)
    a = 0.5 * math.log(
        (scale + _LN_SUBLAYER) ** 3 / (1.0 / schmidt + _LN_SUBLAYER_TERM)
    ) + root3 * math.atan((2.0 * _LN_SUBLAYER - scale) / (root3 * scale))
    b = 0.5 * np.log(
        (scale + r) ** 3 / (1.0 / schmidt + _LN_COEFFICIENT * r**3)
    ) + root3 * np.arctan((2.0 * r - scale) / (root3 * scale))
    return _LN_FACTOR * schmidt ** (2.0 / 3.0) * (a - b) + _LN_OUTER


class ParticlePhysics:
    """Compute size-dependent particle transport properties.

    Provides settling velocity, Brownian diffusion coefficient,
    Cunningham slip correction, deposition velocity, and HEPA filter
    efficiency for each configured particle size class.

    Every method that takes a size class refuses a bool (Python's or
    numpy's) with a TypeError, since ``True`` would read as class 1, and an
    index outside the configured classes with an IndexError.

    Parameters
    ----------
    config : SimConfig
        Simulation configuration containing particle sizes,
        density, fluid properties, boundary layer thickness,
        and HEPA reference data.
    """

    def __init__(self, config: SimConfig) -> None:
        self._particle_sizes = list(config.particle_sizes)
        self._rho_p = config.particle_density
        self._rho_f = config.rho
        self._temperature = config.temperature
        self._mu = config.mu
        self._lambda = config.mean_free_path
        self._nu = config.mu / config.rho
        self._n_classes = len(self._particle_sizes)
        self._hepa_ref_diameters = list(config.hepa_reference.diameters)
        self._hepa_ref_efficiencies = list(config.hepa_reference.efficiencies)

    @property
    def n_classes(self) -> int:
        """Number of particle size classes."""
        return self._n_classes

    @property
    def particle_sizes(self) -> list[float]:
        """Particle diameters in meters for each size class."""
        return list(self._particle_sizes)

    def _diameter(self, size_class: int) -> float:
        """Return particle diameter for the given size class index.

        Parameters
        ----------
        size_class : int
            Index into the particle sizes array.

        Returns
        -------
        float
            Particle diameter in meters.

        Raises
        ------
        TypeError
            If size_class is a bool (``True`` would read as class 1).
        IndexError
            If size_class is outside the valid range.
        """
        if isinstance(size_class, bool | np.bool_):
            raise TypeError(
                f"size_class must be an int, got {type(size_class).__name__}"
            )
        if size_class < 0 or size_class >= self._n_classes:
            raise IndexError(
                f"size_class {size_class} out of range [0, {self._n_classes - 1}]"
            )
        return self._particle_sizes[size_class]

    def cunningham_correction(self, size_class: int) -> float:
        """Compute the Cunningham slip correction factor.

        Accounts for non-continuum effects when particle diameter
        approaches the mean free path of air. The correction is
        significant below 1 um and negligible above ~5 um.

        Parameters
        ----------
        size_class : int
            Index into the configured particle sizes array.

        Returns
        -------
        float
            Dimensionless correction factor, always >= 1.0.

        Notes
        -----
        C_c = 1 + (2*lambda/d_p) * (A1 + A2 * exp(-A3 * d_p / (2*lambda)))

        where A1=1.257, A2=0.4, A3=1.1 (Allen and Raabe, 1985).
        """
        d_p = self._diameter(size_class)
        kn_factor = 2.0 * self._lambda / d_p
        return 1.0 + kn_factor * (
            _CUNNINGHAM_A1
            + _CUNNINGHAM_A2 * math.exp(-_CUNNINGHAM_A3 * d_p / (2.0 * self._lambda))
        )

    def settling_velocity(self, size_class: int) -> float:
        """Compute Stokes settling velocity with Cunningham slip correction.

        Uses the Stokes drag law corrected for slip at small particle sizes.
        Valid for Re_p << 1 (Stokes regime), which holds for all particle
        sizes in the clean room operating range (d_p <= 5 um).

        Parameters
        ----------
        size_class : int
            Index into the configured particle sizes array.

        Returns
        -------
        float
            Terminal settling velocity in m/s. Positive downward.

        Notes
        -----
        v_s = ((rho_p - rho_f) * d_p^2 * g * C_c) / (18 * mu)

        with rho_f the air's density: the particle's weight less the air it
        displaces (prompt 121, audit AUD-30; 0.12% at 1000 kg/m^3 in air,
        where rho_p alone stood until then).
        """
        d_p = self._diameter(size_class)
        c_c = self.cunningham_correction(size_class)
        return ((self._rho_p - self._rho_f) * d_p**2 * GRAVITY * c_c) / (
            18.0 * self._mu
        )

    def diffusion_coeff(self, size_class: int) -> float:
        """Compute Brownian diffusion coefficient via Stokes-Einstein relation.

        Diffusion dominates transport for sub-micron particles. The
        Cunningham correction is applied to account for slip effects.

        Parameters
        ----------
        size_class : int
            Index into the configured particle sizes array.

        Returns
        -------
        float
            Diffusion coefficient in m^2/s.

        Notes
        -----
        D = (k_B * T * C_c) / (3 * pi * mu * d_p)
        """
        d_p = self._diameter(size_class)
        c_c = self.cunningham_correction(size_class)
        return (BOLTZMANN_CONSTANT * self._temperature * c_c) / (
            3.0 * math.pi * self._mu * d_p
        )

    def deposition_velocity(
        self, size_class: int, surface: str, friction: np.ndarray
    ) -> np.ndarray:
        """Deposition velocity onto surfaces of one orientation, by Lai and Nazaroff (2000).

        Parameters
        ----------
        size_class : int
            Index into the configured particle sizes array.
        surface : str
            The surface's orientation: "floor" (upward-facing: a floor or an
            obstacle's top), "ceiling" (downward-facing: a ceiling or an
            obstacle's underside) or "wall" (vertical).
        friction : np.ndarray
            The friction velocity u* at each face, m/s, finite and
            non-negative, any shape; small enough that r+ = d_p u* / (2 nu)
            stays inside the viscous sublayer (below 4.3).

        Returns
        -------
        np.ndarray
            Deposition velocity, m/s, non-negative, the shape of ``friction``.

        Raises
        ------
        ValueError
            If the surface is not one of the three, a friction velocity is
            negative or not finite, or r+ reaches the sublayer's edge.

        Notes
        -----
        With I Table 2's closed form of equation 11 (``lai_nazaroff_integral``),
        v_s the settling velocity and u* the friction velocity::

            vertical:  v_d = u* / I                                (Table 2; eq. 11)
            upward:    v_d = v_s / (1 - exp(-v_s I / u*))          (eq. 16a, Table 2)
            downward:  v_d = v_s / (exp(v_s I / u*) - 1)           (eq. 16b, Table 2)

        As u* goes to zero the vertical and downward velocities go to zero and
        the upward one to v_s, the still air's settling; the forms are written
        with expm1 so they reach those limits without dividing by zero.
        Equation 16b as printed reads ``exp(-v_s+ I) - 1`` in the extracted
        text, which is negative; Table 2's form, positive, is the one its
        derivation gives, and the one used here.
        """
        valid_surfaces = (UPWARD, DOWNWARD, VERTICAL)
        if surface not in valid_surfaces:
            raise ValueError(
                f"surface must be one of {valid_surfaces}, got '{surface}'"
            )
        u_star = np.asarray(friction, dtype=np.float64)
        if not np.all(np.isfinite(u_star) & (u_star >= 0.0)):
            raise ValueError("friction velocities must be finite and non-negative")
        d_p = self._diameter(size_class)
        r_plus = d_p * u_star / (2.0 * self._nu)
        if np.any(r_plus >= _LN_SUBLAYER):
            raise ValueError(
                f"a friction velocity of {float(u_star.max()):.3g} m/s puts the "
                f"{d_p:.3g} m particle's radius beyond the viscous sublayer "
                f"(r+ {float(r_plus.max()):.3g}): Table 2's form does not hold"
            )
        schmidt = self._nu / self.diffusion_coeff(size_class)
        integral = lai_nazaroff_integral(schmidt, r_plus)
        if surface == VERTICAL:
            return u_star / integral
        v_s = self.settling_velocity(size_class)
        with np.errstate(divide="ignore", over="ignore"):
            x = v_s * integral / u_star
            if surface == UPWARD:
                return v_s / -np.expm1(-x)
            return v_s / np.expm1(x)

    def tau_plus(self, size_class: int, friction: np.ndarray) -> np.ndarray:
        """The dimensionless relaxation time tau+ = tau_p u*^2 / nu (Lai and Nazaroff eq. 12).

        Parameters
        ----------
        size_class : int
            Index into the configured particle sizes array.
        friction : np.ndarray
            Friction velocity, m/s.

        Returns
        -------
        np.ndarray
            tau+, with tau_p = C_c rho_p d_p^2 / (18 mu) the relaxation time
            (their equation 12); above about 0.1 (``TRACER_TAU_PLUS``) the
            tracer assumption the deposition model rests on fails (their
            section 2.2).
        """
        d_p = self._diameter(size_class)
        c_c = self.cunningham_correction(size_class)
        tau_p = c_c * self._rho_p * d_p**2 / (18.0 * self._mu)
        return tau_p * np.asarray(friction, dtype=np.float64) ** 2 / self._nu

    def hepa_efficiency(self, size_class: int) -> float:
        """Estimate HEPA filter efficiency via log-space interpolation of reference data.

        Real HEPA filters achieve >= 99.97% efficiency at the most
        penetrating particle size (MPPS, ~0.3 um). This model captures
        the size-dependent trend for use in boundary condition calculations.

        Parameters
        ----------
        size_class : int
            Index into the configured particle sizes array.

        Returns
        -------
        float
            Collection efficiency as a fraction in [0, 1].

        Notes
        -----
        This is a simplified model for boundary condition purposes.
        The minimum efficiency occurs near 0.3 um where neither
        diffusion nor interception dominates. Reference diameters and
        efficiencies are loaded from the simulation configuration.

        For particle sizes not in the reference table, linear
        interpolation in log-diameter space is used.
        """
        d_p = self._diameter(size_class)

        # Clamp to reference range
        if d_p <= self._hepa_ref_diameters[0]:
            return self._hepa_ref_efficiencies[0]
        if d_p >= self._hepa_ref_diameters[-1]:
            return self._hepa_ref_efficiencies[-1]

        # Linear interpolation in log-diameter space
        log_d = math.log(d_p)
        for i in range(len(self._hepa_ref_diameters) - 1):
            log_d_lo = math.log(self._hepa_ref_diameters[i])
            log_d_hi = math.log(self._hepa_ref_diameters[i + 1])
            if log_d_lo <= log_d <= log_d_hi:
                t = (log_d - log_d_lo) / (log_d_hi - log_d_lo)
                return self._hepa_ref_efficiencies[i] + t * (
                    self._hepa_ref_efficiencies[i + 1] - self._hepa_ref_efficiencies[i]
                )

        raise RuntimeError("interpolation loop failed to find enclosing interval")
