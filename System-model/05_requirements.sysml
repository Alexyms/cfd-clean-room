package CFD_Requirements {
    doc /*
     * The requirements of the slices that have landed, carried from docs/SYSTEM.md section 2 word
     * for word (ADR-019 B and H.3): each requirement's statement is its documentation, its
     * rationale with the dated history of its amendments is the documentation named rationale, and
     * the register's own account of what verifies it is the documentation named verifiedBy. Each
     * keeps its status. The suite compares the three with the rows of SYSTEM.md, archived as
     * docs/archive/SYSTEM_2026-12-18.md when the last slice landed (prompt 119); the model is the
     * register now. The requirements raised from obligations on 2026-12-11 (Alex) had no row
     * there: the model is their only copy.
     *
     * Below them are the obligations: what a part takes on at a boundary, stated in SYSTEM.md's
     * interface contracts and cascade rules, each a requirement derived from its parent and each
     * with a verification case (CFD_Verification). An obligation whose parent requirement the
     * model did not hold yet named it as pending until prompt 119, when the last waiting one was
     * derived; one whose origin is a decision record and no requirement of the register names
     * the record.
     */

    private import ScalarValues::*;
    private import RequirementDerivation::*;
    private import CFD_Types::*;
    private import CFD_Architecture::*;
    private import CFD_Logical::*;

    /* --- The register: REQ-T01 to REQ-T14, REQ-A06, REQ-N01 (the pilot) --- */

    requirement def <'REQ-T01'> REQ_T01 {
        doc /*
         * The transport solver shall solve the advection-diffusion equation for particle concentration
         * on the velocity field produced by the NS solver, with each class's diffusivity its Brownian
         * coefficient plus, when the NS solver models turbulence, the turbulent particle diffusivity
         * of REQ-T13.
         */
        doc rationale /*
         * Core physics coupling. Particles are carried by airflow and spread by diffusion. Amended
         * 2026-10-04 (ECR-002, accepted): the diffusivity becomes a per-face field (ADR-012 F); with
         * no turbulence model it is the Brownian coefficient, as before. The turbulent term is built
         * (ECR-002 step 2, prompt 40): the solver takes an eddy viscosity field and forms the face
         * diffusivity from it.
         */
        doc verifiedBy /*
         * VAL-003 (tests/test_diffusion.py), VAL-004 (tests/test_advection.py), unchanged;
         * tests/test_solver_transport.py and tests/test_scalar_scheme.py for the per-face diffusivity
         */
        @ReqMeta { status = RequirementStatus::accepted; kind = RequirementKind::capability; }
    }

    requirement def <'REQ-T02'> REQ_T02 {
        doc /*
         * The transport solver shall support five discrete particle size classes: 0.1, 0.3, 0.5, 1.0,
         * and 5.0 um.
         */
        doc rationale /*
         * Spans the relevant physics regimes from diffusion-dominated to settling-dominated and maps
         * to ISO 14644 classification sizes. Verified By amended 2026-12-11 (Alex): the unit tests
         * named.
         */
        doc verifiedBy /*
         * Unit test: tests/test_particles.py::TestParticlePhysicsUnit::test_n_classes and
         * tests/test_config.py::TestSimConfigValid::test_particle_attributes
         */
        @ReqMeta { status = RequirementStatus::accepted; kind = RequirementKind::capability; }
    }

    requirement def <'REQ-T03'> REQ_T03 {
        doc /*
         * Each size class shall have independent settling velocity computed via Stokes drag with
         * Cunningham slip correction.
         */
        doc rationale /*
         * Settling velocity varies by 1000x across the size range. Cunningham correction is
         * significant below 1 um.
         */
        doc verifiedBy /*
         * VAL-005; the increment's placement by tests/test_solver_transport.py and VAL-014
         * (tests/test_sealed_box.py)
         */
        @ReqMeta { status = RequirementStatus::accepted; kind = RequirementKind::capability; }
    }

    requirement def <'REQ-T04'> REQ_T04 {
        doc /*
         * Each size class shall have independent Brownian diffusion coefficient computed via
         * Stokes-Einstein relation with Cunningham correction.
         */
        doc rationale /*
         * Diffusion dominates transport for sub-micron particles.
         */
        doc verifiedBy /*
         * VAL-006; the operator by VAL-003 (tests/test_diffusion.py)
         */
        @ReqMeta { status = RequirementStatus::accepted; kind = RequirementKind::capability; }
    }

    requirement def <'REQ-T05'> REQ_T05 {
        doc /*
         * The transport solver shall conserve total particle mass to within 0.01% across all timesteps
         * (mass in domain + mass out = mass in + mass from sources).
         */
        doc rationale /*
         * Basis stated 2026-11-12 (Alex): a particle counter at the ISO 14644-1 Class 5 limit resolves
         * concentrations to about 10% (the counting statistics of a one-minute sample and the
         * counter's efficiency at its threshold size), so a bookkeeping error below 1% of that, 0.1%,
         * cannot change a reading; 0.01% is ten times inside it, and ADR-011 G derives
         * `mass_imbalance_tol` from it, so it is kept. The finite-volume advection conserves by
         * construction; the implicit diffusion solve, stopped on its largest cell residual, does not
         * (`docs/reports/budget_residual_mechanism.md`, Phase 4's condition 1, met 2026-11-12). Its
         * leftover is to be booked as its own budget term, the solve to stop only when a step's
         * leftover is within its share of this limit over the run, and a run whose accumulated
         * leftover reaches the limit to be refused (prompt 78), so the accumulated error stays below
         * the requirement by construction and the budget, every term booked, closes to rounding as the
         * check on numerical bugs.
         */
        doc verifiedBy /*
         * VAL-007 (tests/test_conservation.py, its criterion transport.conservation_limit); the
         * leftover's booking, share and refusal (ADR-016, prompt 78):
         * tests/test_conservation_budget.py (the leftover, its bound, the absent argument bit for bit
         * for transport and for k and eps, MassBudget's term, the share and the refusal) and
         * tests/test_time_integration.py::TestConservationBudget (an 80x30 window spanning a release
         * closed to rounding at every step and class, every step within its share and the accumulated
         * leftover within the bound, the runner's exit 1 on a breach with the checkpoint left, an
         * older run file read and its restart refused); `docs/reports/conservation_budget.md`
         */
        @ReqMeta { status = RequirementStatus::accepted; kind = RequirementKind::capability; }
    }

    requirement def <'REQ-T06'> REQ_T06 {
        doc /*
         * The transport solver shall accept an external force field parameter (v_ext) for future
         * extension to electrostatic precipitation modeling. The parameter shall be structurally
         * present but set to zero in v1.
         */
        doc rationale /*
         * Architectural extensibility per ADR-007. Avoids future refactoring of the solver interface.
         * Note added 2026-10-03 (ADR-011 C; premise review 30 S9): the planned transport contract
         * types v_ext as a per-class drift velocity on the staggered faces, FaceVelocities-shaped. In
         * the Stokes regime a body force on a particle is a drift velocity through the class's
         * mobility, which is how settling_velocity treats gravity, so a force field is converted once
         * by its owner with ParticlePhysics and the solver adds faces. The text above is not amended.
         */
        doc verifiedBy /*
         * Architecture review; tests/test_solver_transport.py (v_ext accepted, applied and bounded in
         * stable_dt)
         */
        @ReqMeta { status = RequirementStatus::accepted; kind = RequirementKind::designConstraint; }
    }

    requirement def <'REQ-T07'> REQ_T07 {
        doc /*
         * Pure diffusion from a point source shall produce a Gaussian concentration profile with L2
         * error < 1% vs the analytical solution.
         */
        doc rationale /*
         * Validates the diffusion discretization independently of advection.
         */
        doc verifiedBy /*
         * VAL-003 (tests/test_diffusion.py)
         */
        @ReqMeta { status = RequirementStatus::accepted; kind = RequirementKind::capability; }
    }

    requirement def <'REQ-T08'> REQ_T08 {
        doc /*
         * Advection of a concentration pulse in a uniform flow shall preserve peak location to within
         * 1 cell width and maintain pulse shape.
         */
        doc rationale /*
         * Validates advection discretization. Excessive numerical diffusion indicates the scheme is
         * too dissipative.
         */
        doc verifiedBy /*
         * VAL-004 (tests/test_advection.py, both rows)
         */
        @ReqMeta { status = RequirementStatus::accepted; kind = RequirementKind::capability; }
    }

    requirement def <'REQ-T09'> REQ_T09 {
        doc /*
         * The particles module shall compute each size class's deposition velocity onto each wall face
         * from the face's friction velocity and orientation (upward-facing, downward-facing, vertical)
         * by the three-layer model of Lai and Nazaroff (2000), with gravitational settling assisting
         * deposition onto upward-facing surfaces and opposing it on downward-facing ones.
         */
        doc rationale /*
         * A fixed laminar film decoupled from the flow underpredicts turbulent deposition on vertical
         * surfaces and gives positive deposition on downward-facing surfaces that gravity opposes
         * (audit AUD-04, 2026-12-18). Lai and Nazaroff's model is the standard indoor form and has
         * published curves to check against. Amended 2026-12-19 (Alex, prompt 121); the earlier text,
         * accepted, was: "The particles module shall compute gravitational and diffusional deposition
         * velocity for each size class, parameterized by boundary layer thickness and surface
         * orientation (floor, ceiling, wall)", with the rationale "Deposition velocity is a boundary
         * condition input for the transport solver. Floor deposition includes gravitational
         * settling; ceiling and wall deposition are diffusion-only."
         */
        doc verifiedBy /*
         * VAL-010 (amended), VAL-025
         */
        @ReqMeta { status = RequirementStatus::accepted; kind = RequirementKind::capability; }
    }

    requirement def <'REQ-T10'> REQ_T10 {
        doc /*
         * The particles module shall estimate HEPA filter collection efficiency for each size class
         * via interpolation of reference efficiency data.
         */
        doc rationale /*
         * HEPA efficiency determines the particle removal rate at supply vent boundaries. Efficiency
         * varies by particle size with a minimum at the most-penetrating particle size (~0.3 um).
         */
        doc verifiedBy /*
         * VAL-011
         */
        @ReqMeta { status = RequirementStatus::accepted; kind = RequirementKind::capability; }
    }

    requirement def <'REQ-T11'> REQ_T11 {
        doc /*
         * A spatially uniform concentration field advected by a face velocity field that meets
         * REQ-S04's per-cell and domain-sum clauses at its stop, with every inlet carrying the same
         * concentration and with diffusion, settling, deposition and sources switched off, shall stay
         * uniform: after a simulated time T the largest over non-SOLID cells of a cell's relative
         * departure from its initial value shall not exceed the largest over cells of |b_P| T / (rho
         * V_P), where b_P is the cell's mass imbalance in that field and V_P its volume.
         */
        doc rationale /*
         * Proposed by ADR-011 (PR 30), section G; reworded 2026-10-03 on premise review 30 B3, B4 and
         * S13 (the inlet clause, the per-cell form, and the product configuration moved to a
         * deliverable). A per-cell velocity imbalance is a source or sink of particle mass (ADR-010,
         * Consequences, For Phase 3), and a conservative face-flux scheme that is exact on a uniform
         * field turns the stopping rule's bound into a drift rate, b_P / (rho V_P) per second in cell
         * P. Advection alone does not preserve a uniform field at an inlet carrying a different value,
         * so every inlet carries the uniform value. VAL-007's budget closes by telescoping on any face
         * field and cannot see this; the two instruments are kept apart. Measured on the saved VAL-001
         * 80x40 histories at the stop: 7.05e-9 per second in the worst cell, 0.0025% per hour
         * (results/builder30/constancy_drift.json; the derivation is ADR-011 G). The bound is stated
         * for face fields produced under `error_estimate`; the product configuration runs under
         * `velocity_step` today and moves to `error_estimate` with `mass_imbalance_tol <= 1e-4 rho
         * V_min / t_end` when the product case is measured (Alex, 2026-10-03; ADR-011 decision 6).
         */
        doc verifiedBy /*
         * VAL-012 (tests/test_constancy.py)
         */
        @ReqMeta { status = RequirementStatus::accepted; kind = RequirementKind::capability; }
    }

    requirement def <'REQ-T12'> REQ_T12 {
        doc /*
         * Concentration shall be non-negative at every cell and every time step, and under pure
         * advection shall never exceed the largest value present in the field and at its inlets.
         */
        doc rationale /*
         * Added 2026-10-03 (Alex; ADR-011 decision 4, premise review 30 S1). A concentration below
         * zero is physically meaningless, a negative value at a sensor is a reading the monitor cannot
         * interpret, and Phase 5 scores these fields against ISO limits. No linear scheme above first
         * order is monotone (Godunov), so the transport solver bounds QUICK's face value with a TVD
         * limiter under forward Euler at Courant number at most 1/2, where each update is a convex
         * combination of neighbouring values (ADR-011 B); clipping after the step was rejected because
         * it creates mass. The bounds are exact up to rounding, and the tests allow 1e-14 of the peak.
         */
        doc verifiedBy /*
         * VAL-013 (tests/test_smith_hutton.py); VAL-004's no-negative clause
         * (tests/test_advection.py); VAL-014 on a step front (tests/test_sealed_box.py); the implicit
         * sink by tests/test_solver_transport.py
         */
        @ReqMeta { status = RequirementStatus::accepted; kind = RequirementKind::capability; }
    }

    requirement def <'REQ-T13'> REQ_T13 {
        doc /*
         * With the turbulence model on, each class's diffusivity on every interior face shall be its
         * Brownian coefficient plus `nu_t / Sc_t`, Sc_t configurable.
         */
        doc rationale /*
         * The classes are tracers to the turbulence (ADR-012 F); Sc_t is configurable and 0.7 in the
         * default configuration (ADR-012 decision 8). Added 2026-10-04 (ECR-002, accepted); built in
         * ECR-002 step 2 (prompt 40, 2026-10-07): the face value of nu_t is the distance-weighted
         * harmonic mean of the two cell values, zero when either is; Sc_t is the optional
         * `transport.turbulent_schmidt`, with no default in code; a call without the field is bitwise
         * the laminar path (REQ-S16).
         */
        doc verifiedBy /*
         * tests/test_scalar_scheme.py::TestPiecewiseDiffusivity (a dense solve with a piecewise
         * diffusivity, and its mean-diffusivity control);
         * tests/test_solver_transport.py::TestEddyViscosityFaceRule, TestEddyViscosityRefusals,
         * TestEddyViscosityPositivity, TestEddyViscosityNoneAndZero and
         * TestEddyViscosityIsADiffusivity; VAL-007, VAL-012 and VAL-013 rerun with an eddy-viscosity
         * field (the `with_an_eddy_viscosity_field` tests of tests/test_conservation.py,
         * tests/test_constancy.py and tests/test_smith_hutton.py)
         */
        @ReqMeta { status = RequirementStatus::accepted; kind = RequirementKind::capability; }
    }

    requirement def <'REQ-T14'> REQ_T14 {
        doc /*
         * With the turbulence model on, the transport solver's spreading of a passive scalar released
         * from a line source in decaying grid turbulence shall match the measured plume width in the
         * far field within a stated allowance, the near-field width reported beside it.
         */
        doc rationale /*
         * VAL-024's width clause verifies no earlier requirement: REQ-T13 states the diffusivity's
         * formula, which the solver meets by construction, and nothing required the formula to spread
         * a scalar as a measurement does. Added 2026-10-30 (ADR-015 G, accepted by Alex). The
         * allowance is Alex's decision of 2026-10-30 (ADR-015 A): the width within 20% of Warhaft's
         * (1984) measured one at 20 and 50 mesh lengths downstream of the source, the stations inside
         * the range that bears on the sensors; 5 and 10 are reported, not scored (the free fall), and
         * 80 and 100 are reported and carried as a limit (the model's plume is about a fifth narrower
         * than measured there).
         */
        doc verifiedBy /*
         * tests/test_line_source.py::TestVal024 (VAL-024, prompt 71: the plume's width within 20% of
         * Warhaft's (1984) measured one at 20 and 50 mesh lengths, on 280x50 in the suite; the harness
         * rows `val024_280x50` and `val024_560x100` carry the same comparison), TestCriterion,
         * TestReaders and TestReferenceData (the readers, the allowances and the digitised data, each
         * against a constructed answer or the table T8 of docs/reports/probe70/digitised70c.md); the
         * planted defects of ADR-015 A in the same file
         */
        @ReqMeta { status = RequirementStatus::accepted; kind = RequirementKind::capability; }
    }

    requirement def <'REQ-A06'> REQ_A06 {
        doc /*
         * The alert monitor shall read concentration fields but never modify them.
         */
        doc rationale /*
         * Separation of concerns. Monitoring is observation, not intervention.
         */
        doc verifiedBy /*
         * Architecture review; VAL-009's tests (`tests/test_alert_latency.py`: the fields not
         * writeable and bitwise unchanged across every update of a run)
         */
        @ReqMeta { status = RequirementStatus::accepted; kind = RequirementKind::capability; }
    }

    requirement def <'REQ-N01'> REQ_N01 {
        doc /*
         * The simulation shall enforce the CFL condition for numerical stability at every timestep.
         */
        doc rationale /*
         * Explicit advection schemes are conditionally stable. Violating CFL produces divergent
         * solutions.
         */
        doc verifiedBy /*
         * Unit test (tests/test_solver_transport.py: stable_dt, and a step above it refused)
         */
        @ReqMeta { status = RequirementStatus::accepted; kind = RequirementKind::designConstraint; }
    }

    /* --- The foundation (migration slice 1, prompt 116): REQ-C01 to REQ-C04, REQ-S07,
     * REQ-S11, REQ-S12.1 --- */

    requirement def <'REQ-C01'> REQ_C01 {
        doc /*
         * All simulation parameters shall be defined in a single YAML configuration file. No
         * simulation parameter shall be hardcoded in source modules.
         */
        doc rationale /*
         * Lesson from Stock Transformer: scattered parameters cause synchronization failures.
         */
        doc verifiedBy /*
         * Architecture review
         */
        @ReqMeta { status = RequirementStatus::accepted; kind = RequirementKind::capability; }
    }

    requirement def <'REQ-C02'> REQ_C02 {
        doc /*
         * The configuration loader shall validate all parameters at load time and raise clear
         * errors for missing keys, out-of-range values, and type mismatches.
         */
        doc rationale /*
         * Fail fast. Do not let invalid config propagate to a solver crash 10 minutes into a run.
         * Since 2026-10-03 (PR 31, Alex's decisions 1 to 3 on review 31) this covers a boundary
         * segment carrying a key it does not accept, two segments overlapping on one edge, a
         * concentration key on an inlet whose normal velocity is zero, and a NaN or infinite value
         * wherever a number is expected: each would change the physics with no message if it
         * loaded.
         */
        doc verifiedBy /*
         * Unit test
         */
        @ReqMeta { status = RequirementStatus::accepted; kind = RequirementKind::capability; }
    }

    requirement def <'REQ-C03'> REQ_C03 {
        doc /*
         * Scenario configuration files shall inherit from a base configuration and override
         * specific parameters only.
         */
        doc rationale /*
         * Avoids duplicating the full config for each scenario. Changes to base config
         * automatically propagate.
         */
        doc verifiedBy /*
         * Unit test (tests/test_config.py, TestScenarioInheritance and
         * test_the_reference_scenarios_extend_the_default_room; ADR-014 step 1)
         */
        @ReqMeta { status = RequirementStatus::accepted; kind = RequirementKind::capability; }
    }

    requirement def <'REQ-C04'> REQ_C04 {
        doc /*
         * Physical constants (Boltzmann constant, gravity, air properties at standard conditions)
         * shall be defined in exactly one location.
         */
        doc rationale /*
         * No duplication of constants across modules.
         */
        doc verifiedBy /*
         * Architecture review
         */
        @ReqMeta { status = RequirementStatus::accepted; kind = RequirementKind::capability; }
    }

    requirement def <'REQ-S07'> REQ_S07 {
        doc /*
         * The solver shall use a staggered (MAC) variable arrangement with pressure at cell
         * centers, u-velocity at east-west cell faces, and v-velocity at north-south cell faces.
         */
        doc rationale /*
         * Staggered arrangement provides natural pressure-velocity coupling without Rhie-Chow
         * interpolation artifacts. Eliminates checkerboard modes by construction and enables exact
         * discrete continuity enforcement. Required by ECR-001, whose motivating VAL-002
         * v-velocity error was later found to be measured against a corrupted Ghia table (ECR-001
         * erratum, 2026-09-22); the wall mass leak it also cites stands.
         */
        doc verifiedBy /*
         * Architecture review, VAL-001, VAL-002
         */
        @ReqMeta { status = RequirementStatus::accepted; kind = RequirementKind::designConstraint; }
    }

    requirement def <'REQ-S11'> REQ_S11 {
        doc /*
         * The mesh shall support independent geometric stretching in x and y directions, clustered
         * toward both walls of an axis and mirrored about its midpoint, specified per axis by
         * either the wall-adjacent cell width or the geometric expansion ratio, the other derived
         * from the cell count.
         */
        doc rationale /*
         * Enables resolution clustering near walls without uniform refinement of the entire
         * domain. Required by ECR-001. Amended 2026-09-30 (ECR-001 step 9) to what step 1 built.
         * The earlier text asked for the spacing and the ratio per wall, but at a fixed cell count
         * a symmetric geometric distribution has one free parameter (ECR-001 criterion 2 note),
         * and the two walls of an axis share it. Clustering toward one wall of an axis only, or
         * toward an interior region, is not built.
         */
        doc verifiedBy /*
         * Unit test
         */
        @ReqMeta { status = RequirementStatus::accepted; kind = RequirementKind::designConstraint; }
    }

    requirement def <'REQ-S12.1'> REQ_S12_1 {
        doc /*
         * The interpretation of configured boundary segments (which segment covers a point on a
         * domain edge, its type, and the velocity it prescribes there) shall be implemented once
         * and shared by every boundary imposition layer.
         */
        doc rationale /*
         * Derived from REQ-S12, for modularity rather than physics: the staggered velocity layer
         * reads one configuration interpretation today, and the Phase 3 concentration layer
         * (`src/boundary_concentration.py`, decided 2026-10-02) will be its second reader; a
         * second copy could drift between them.
         */
        doc verifiedBy /*
         * Unit test
         */
        @ReqMeta { status = RequirementStatus::accepted; kind = RequirementKind::capability; }
    }

    /* --- The flow solve (migration slice 2, prompt 117): REQ-S01 to REQ-S05, REQ-S08 to
     * REQ-S10, REQ-S12 to REQ-S18, REQ-N04 --- */

    requirement def <'REQ-S01'> REQ_S01 {
        doc /*
          * The NS solver shall converge to a steady-state velocity field with residuals below a
          * configurable tolerance.
         */
        doc rationale /*
          * Velocity field accuracy depends on convergence. Divergent or under-converged solutions
          * produce meaningless transport results. Clarified 2026-09-24, not amended: under the
          * staggered solver's `error_estimate` stopping rule (`src/stopping.py`) the configurable
          * tolerance, `iteration_error_tol`, applies to the estimated iteration error, the velocity
          * step times rho_hat / (1 - rho_hat) over the largest prescribed boundary velocity, with
          * rho_hat the step's fitted geometric rate. A small step is not a small error: the error
          * left is about the step times rho / (1 - rho), and rho approaches 1 under refinement. The
          * velocity-step residual against `convergence_tol` stays the default rule and keeps its
          * meaning. See `docs/reports/stopping_rule_evidence.md`, sections 4 and 9. Clarified again
          * 2026-10-04 (ECR-002, accepted), not amended: with the turbulence model on, the
          * `error_estimate` rule also requires the estimated iteration error of the eddy viscosity,
          * over a scale from boundary data (the molecular viscosity plus the largest inlet eddy
          * viscosity), below `iteration_error_tol` (condition (e)), and the rule version a solve
          * records is 3 without (e) and 4 with it. Momentum and transport read nu_t, so a solve
          * must not stop with it still moving (ADR-012 E). Built in ECR-002 step 6 (prompt 45,
          * 2026-10-09): `ErrorEstimateRule(..., nu_scale=...)`, its version a property of the rule,
          * which the solver reports (`rule_version`); every VAL-016 run stops under version 4 with
          * (e) the last condition to hold. Clarified again 2026-10-11 (Alex, prompt 50; ADR-012 E,
          * amended), not amended: (e)'s scale is the molecular viscosity plus the median eddy
          * viscosity of the FLUID cells of the iterate just computed, formed every outer iteration
          * (`stopping.viscosity_scale`) and passed with the step (`ErrorEstimateRule(...,
          * viscosity_condition=True)`, `update(..., nu_scale=...)`), and the version with (e) on is
          * 5. The inlet value was hundreds of times smaller than what a room with weak inlet
          * turbulence makes, and no Annex 20 row could stop under it
          * (`docs/reports/ecr002_val017_annex20.md`, section 5.2;
          * `docs/reports/ecr002_rule_e_scale.md`).
         */
        doc verifiedBy /*
          * VAL-001, VAL-002; with the turbulence model, tests/test_stopping.py (the (e) tests, the
          * scale's median and its per-step use since prompt 50),
          * tests/test_coupled_solve.py::TestWhatTheSolverExposes (the step and the scale the solver
          * hands (e) each outer iteration, prompts 45b and 50), VAL-016
          * (tests/test_turbulent_channel.py), VAL-017 (the harness row `val017_216x72`) and VAL-018
          * (the harness row `val018_320x120`, which stops by the rule at 4,389 outer iterations on
          * the product configuration; docs/reports/ecr002_step8_product.md, prompt 56)
         */
        @ReqMeta { status = RequirementStatus::accepted; kind = RequirementKind::capability; }
    }

    requirement def <'REQ-S02'> REQ_S02 {
        doc /*
          * The NS solver shall reproduce the Poiseuille flow parabolic velocity profile with L2
          * error < 1% on an 80x40 grid.
         */
        doc rationale /*
          * Validates basic FV discretization and pressure-velocity coupling against an exact
          * analytical solution. Amended 2026-09-30 (ECR-001 step 9): the criterion returns from
          * 2.5% to the original 1%, as ECR-001 section 6 records for the supersession of ADR-008,
          * now that wall conditions are imposed directly on the staggered components (REQ-S12). The
          * staggered solver measures 4.107e-4 on the uniform 80x40 grid and 3.024e-3 on the same
          * grid clustered to a wall cell of 0.1 H / ny, and converges at order 1.99 under uniform
          * refinement, judged without a reference (ECR-001 criteria 1, 2 and 4;
          * `docs/reports/val001_revalidation_step7.md`, addendum, under stopping rule version 3).
          * The 2.5% and its O(h) rationale belonged to the collocated ghost-cell walls (ADR-008),
          * which measured 2.036e-2 against ADR-008's 2.5%; retired, tag `collocated-final`. Since
          * ECR-003 (closed 2026-10-07) the pressure correction is solved by conjugate gradients,
          * and the measured values are those of the `staggered-cg` rows at 311034e: 4.108e-4
          * uniform and 3.024e-3 clustered (`docs/reports/ecr003_step2_baseline.md`, section 4). The
          * order 1.99 was measured under the weighted Jacobi correction and is not retaken; the
          * measured CG-against-Jacobi field differences can move it by at most 0.003, and the
          * realized change under CG is at most 3e-4 (section 10 there).
         */
        doc verifiedBy /*
          * VAL-001
         */
        @ReqMeta { status = RequirementStatus::accepted; kind = RequirementKind::capability; }
    }

    requirement def <'REQ-S03'> REQ_S03 {
        doc /*
          * The NS solver shall reproduce the lid-driven cavity centerline velocity profiles at Re =
          * 100 with a maximum error below 2% of the lid speed against Marchi, Suero and Araki
          * (2009), reference `marchi_2009_re100`. Ghia et al. (1982), reference
          * `ghia_1982_re100_r2`, is reported beside it and is not scored.
         */
        doc rationale /*
          * Validates nonlinear advection, 2D pressure gradients, and recirculation handling.
          * Amended 2026-09-30 (ECR-001 step 9), per the amendment of 2026-09-24 under ECR-001
          * criteria 3 and 3a: scored against Ghia, a correctly converging scheme meets a floor of
          * about 0.005 in u on the vertical centerline near y = 0.85 and 0.009 in v at the jet
          * stations by the right wall, which is Ghia's own error, and a series that must fall under
          * refinement then fails the right answer (`docs/reports/cavity_reference_marchi.md`,
          * section 5). The staggered solver measures u 1.057e-3 and v 7.356e-4 of the lid speed at
          * 80x80 against Marchi, falling at second order from 20x20
          * (`docs/reports/val002_revalidation_step8.md`). Until 2026-09-22 the Ghia v table in use
          * was not Ghia's (ECR-001 erratum, section 12). Since ECR-003 (closed 2026-10-07), under
          * `staggered-cg` at 311034e: u 1.057e-3 and v 7.356e-4 of the lid speed at 80x80
          * (`docs/reports/ecr003_step2_baseline.md`, section 4). The second-order fall (2.24 and
          * 2.11 in u, 2.12 and 2.07 in v) was measured under the weighted Jacobi correction and is
          * not retaken; the measured field differences can move each order by at most 6e-4 (section
          * 10 there).
         */
        doc verifiedBy /*
          * VAL-002
         */
        @ReqMeta { status = RequirementStatus::accepted; kind = RequirementKind::capability; }
    }

    requirement def <'REQ-S04'> REQ_S04 {
        doc /*
          * The velocity field shall satisfy the incompressibility constraint (divergence-free) to
          * within configurable tolerance at every cell.
         */
        doc rationale /*
          * Mass conservation is fundamental. FV enforces this by construction, but numerical errors
          * can accumulate. Clarified 2026-09-24, not amended: under the `error_estimate` stopping
          * rule the per-cell tolerance, `mass_imbalance_tol`, is enforced at stopping. A solve is
          * not converged until the worst absolute per-cell mass imbalance of its field is below it,
          * which the velocity-step rule never checked. On an open domain the imbalance sets a drift
          * of the through-flow that the velocity step does not see, and the per-cell bound alone
          * lets that drift grow with the number of cells upstream, more on every finer grid. So the
          * rule also requires the summed absolute imbalance, over rho times the inflow (on a closed
          * domain rho times the velocity scale times the longer side), to be below
          * `iteration_error_tol`. The flux through any cross-section differs from the inflow by at
          * most the summed imbalance on one side of it, so this bounds the drift relative to the
          * through-flow on any grid. Clarified again 2026-09-30: the rule also requires the
          * absolute value of the signed imbalance summed over the domain, the net mass flux out of
          * it, to be below `mass_imbalance_tol`. That is ECR-001 criterion 6's domain-sum clause at
          * the bound the criterion names, beside the per-cell clause above. See
          * `docs/reports/stopping_rule_evidence.md`, sections 4, 5, 9 and 10. Verification
          * corrected 2026-09-30 (ECR-001 step 9): VAL-007 is the transport solver's conservation
          * test (REQ-T05) and does not exist before Phase 3. The staggered VAL-001 and VAL-002
          * tests assert the stop `error_estimate_and_continuity`, which this tolerance gates.
          * Clarified again 2026-10-06 (ECR-003, accepted), not amended: the corrected faces'
          * per-cell imbalance equals the residual of the p' equation, so `pressure_rtol` bounds it
          * relative to u*'s, and the stopping rule's per-cell condition can hold only where
          * `pressure_rtol` times the 2-norm of b is below `mass_imbalance_tol`. Under ADR-011 G
          * that tolerance shrinks with the smallest cell volume (3.2e-9 kg/s per metre on 200x75,
          * 8e-10 on 400x150), and the standing norm of b at the product's converged state is not
          * measured; the default 1e-8 met the condition on every case measured
          * (`docs/reports/pressure_solver_ecr003.md`, sections 8 and 12).
         */
        doc verifiedBy /*
          * Unit test, VAL-001, VAL-002; VAL-007 from Phase 3; tests/test_pressure.py (the identity
          * between the residual and the corrected faces' imbalance)
         */
        @ReqMeta { status = RequirementStatus::accepted; kind = RequirementKind::capability; }
    }

    requirement def <'REQ-S05'> REQ_S05 {
        doc /*
          * The solver shall use the SIMPLE algorithm for pressure-velocity coupling.
         */
        doc rationale /*
          * Industry-standard approach. Well-documented, stable, compatible with structured grids.
         */
        doc verifiedBy /*
          * Architecture review
         */
        @ReqMeta { status = RequirementStatus::accepted; kind = RequirementKind::designConstraint; }
    }

    requirement def <'REQ-S08'> REQ_S08 {
        doc /*
          * The pressure correction equation shall be solved by the conjugate gradient method
          * preconditioned by one V-cycle of an additive-correction multigrid, or by its diagonal on
          * request, from p' = 0, until the residual r = b + A p', where b is the discrete
          * divergence of u* and r is the corrected faces' mass imbalance, has a 2-norm at most
          * `pressure_rtol` times the 2-norm of b, or at most a rounding floor of 1e-13 times F, the
          * stopping rule's flux scale, confirmed on the true residual at exit, or until the
          * configured iteration cap, which the correction reports. On a closed domain b is
          * projected onto the range of the operator before the solve and the stop reads the
          * projected residual.
         */
        doc rationale /*
          * Amended 2026-10-06 (ECR-003, accepted; ADR-013) and again 2026-10-14 (prompt 54), built
          * in ECR-003 step 1 (`src/pressure.py`). The requirement's rationale was per-cell data
          * parallelism for the GPU: each Jacobi sweep updates every cell from the previous iterate,
          * one thread per cell. A CG iteration keeps that for its two per-cell operations, the
          * five-point product and the diagonal preconditioner, and adds three global reductions,
          * which GPU libraries provide; the single array operation per iteration is traded for
          * them. Weighted Jacobi needs 28,000 to 378,000 sweeps per correction on the product mesh
          * to reach a relative residual of 1e-3 to 3e-3; CG reaches 1e-8 in about 860 iterations,
          * 0.16 s (`docs/reports/pressure_solver_ecr003.md`, sections 7 and 9). The floor is in the
          * text because on a closed domain it, not the relative level, can end a correction
          * (section 12.2 there). History: from 2026-04-15 the text read "solved using Jacobi
          * iteration"; clarified 2026-09-22, not amended, to weighted Jacobi with w = 2/3, because
          * the plain update has an exact -1 eigenvalue on the closed-domain system
          * (`docs/reports/pressure_correction_step5.md`, sections 3 and 5), a clarification ADR-013
          * supersedes. Amended 2026-10-14 (prompt 54, Alex's decision on
          * `docs/reports/pressure_multigrid.md`, section 8): ADR-013 decision 1's named successor,
          * built as an option in prompt 53 (`src/multigrid.py`), is the default preconditioner: one
          * additive-correction multigrid V-cycle per CG iteration, data-parallel per cell on every
          * level, with the stop, the floor and the cap unchanged. The solver key
          * `pressure_preconditioner: jacobi` selects the diagonal, which every result stored before
          * prompt 54 used, for parity work and the Phase 6 port.
         */
        doc verifiedBy /*
          * tests/test_pressure.py: CG against a dense solve on open and closed systems, the stop,
          * the floor, the true-residual check, the cap and its flag; VAL-001 and VAL-002 under the
          * change (ECR-003 step 2); tests/test_multigrid.py: the multigrid preconditioner's coarse
          * operators against the dense Galerkin product, its symmetry and positivity, MG-PCG
          * against Jacobi-PCG and a dense solve, the `jacobi` path bitwise the base loop and the
          * absent key bitwise the multigrid correction
         */
        @ReqMeta { status = RequirementStatus::accepted; kind = RequirementKind::designConstraint; }
    }

    requirement def <'REQ-S09'> REQ_S09 {
        doc /*
          * The advection term shall be discretized using the QUICK scheme (Leonard 1979) with
          * specialized stencils at boundary-adjacent cells.
         */
        doc rationale /*
          * QUICK provides second-order accuracy globally on smooth flows, appropriate for the
          * moderate-Peclet regime of cleanroom flows. Does not require first-order upwind fallback
          * of hybrid schemes. Required by ECR-001.
         */
        doc verifiedBy /*
          * VAL-001, VAL-002
         */
        @ReqMeta { status = RequirementStatus::accepted; kind = RequirementKind::designConstraint; }
    }

    requirement def <'REQ-S10'> REQ_S10 {
        doc /*
          * Under-relaxation factors for velocity (default 0.7), pressure (default 0.3) and, with
          * the turbulence model on, the eddy viscosity (`alpha_turbulence`) shall be configurable
          * via the YAML configuration.
         */
        doc rationale /*
          * SIMPLE requires under-relaxation for stability. Factors control convergence rate vs.
          * stability tradeoff. Configurable per REQ-C01. Amended 2026-10-04 (ECR-002, accepted):
          * the coupled iteration feeds mu_t back into momentum (ADR-012 D), so its under-relaxation
          * is configured with the other two. `alpha_turbulence` is validated at load since ECR-002
          * step 1 and read from step 6.
         */
        doc verifiedBy /*
          * Unit test
         */
        @ReqMeta { status = RequirementStatus::accepted; kind = RequirementKind::designConstraint; }
    }

    requirement def <'REQ-S12'> REQ_S12 {
        doc /*
          * Dirichlet velocity boundary conditions shall be imposed directly on the staggered
          * velocity components at the physical wall location, without ghost cell interpolation.
         */
        doc rationale /*
          * Eliminates the O(h) wall accuracy limitation previously documented in ADR-008. Required
          * by ECR-001.
         */
        doc verifiedBy /*
          * Unit test, VAL-001
         */
        @ReqMeta { status = RequirementStatus::accepted; kind = RequirementKind::designConstraint; }
    }

    requirement def <'REQ-S13'> REQ_S13 {
        doc /*
          * The NS solver shall expose the face velocities of its last solve on their staggered
          * storage locations: u on vertical faces [ny, nx+1], v on horizontal faces [ny+1, nx],
          * float64, contiguous, read-only copies, whose two-face averages are the returned cell
          * means and whose per-cell mass imbalance is `last_mass_imbalance`; when the solve stopped
          * by `error_estimate`, that imbalance satisfies REQ-S04's per-cell and domain-sum clauses.
         */
        doc rationale /*
          * Proposed by ADR-011 (PR 30), section A, status Proposed. Continuity is enforced on the
          * faces and the returned cell means are their averages, which do not carry it (ADR-010,
          * Consequences); the transport solver advects with the face fluxes, the constancy test
          * (REQ-T11) predicts its drift from their imbalance, and reconstructing faces from the
          * means would give an O(h^2) imbalance the stopping rule never bounded. Adding the
          * attribute changes no existing signature.
         */
        doc verifiedBy /*
          * tests/test_solver_staggered.py::TestFaceVelocities (the first two promises, bitwise) and
          * tests/test_solver_staggered.py::test_val001_40x20_continuity_remeasured_from_the_exposed_faces
          * (the continuity clause, validation marker); VAL-012 (tests/test_constancy.py, planned)
         */
        @ReqMeta { status = RequirementStatus::accepted; kind = RequirementKind::designConstraint; }
    }

    requirement def <'REQ-S14'> REQ_S14 {
        doc /*
          * When configured, the NS solver shall model turbulence with the k-epsilon model in the
          * variant ADR-012 A names, adding the eddy viscosity `rho C_mu k^2 / eps` to the molecular
          * viscosity in the momentum equation's diffusive and stress terms.
         */
        doc rationale /*
          * The product room runs at Re 89,500 on its height, and the laminar solver, validated at 5
          * and 100, does not converge on it (`docs/reports/product_case_reynolds.md`); decision 1
          * of 2026-10-04 chose k-epsilon. Added 2026-10-04 (ECR-002, accepted). The model on a
          * prescribed face field built in ECR-002 step 1 (`src/turbulence.py`, both variants); its
          * coupling into momentum is steps 4 and 6. Step 4 (prompt 43, 2026-10-08) built momentum's
          * side: `MomentumPredictor.predict` takes a cell viscosity field with ADR-012 D's face
          * rule and form b's stress source, and `StaggeredSolver.solve_steady` a prescribed
          * `eddy_viscosity`, handed on as `mu + rho nu_t`; the model's field reaches it in step 6.
          * Step 6 (prompt 45, 2026-10-09) built the coupled solve: with the turbulence section,
          * each outer iteration predicts with the model's under-relaxed nu_t, corrects, and steps k
          * and eps on the corrected faces (ADR-012 D's note of that date); the product room's run
          * is prompt 46's measurement.
         */
        doc verifiedBy /*
          * VAL-015 (tests/test_decaying_turbulence.py, both variants), VAL-016
          * (tests/test_turbulent_channel.py: the developed 2D Couette profile equals the same-grid
          * 1D solve to 1e-4, and the model's core k is within 1% of u_tau^2 / sqrt(C_mu); the full
          * matrix in docs/reports/probe45/), tests/test_coupled_solve.py (the first outer iteration
          * rebuilt by hand, bitwise), VAL-018 (the harness row `val018_320x120` and
          * docs/reports/ecr002_step8_product.md: the product room and two layouts on the exact grid
          * pair, the ranking stable under refinement and across the Schmidt number's range; prompt
          * 56); VAL-017 (tests/test_annex20.py: the Annex 20 case on 216x72 pinned to its record
          * and compared with the measurements unscored, its convergence clause a strict xfail until
          * condition (e)'s scale is decided; docs/reports/ecr002_val017_annex20.md, prompt 49) and
          * VAL-019 (tests/test_backward_step.py: the step case's loader, data and readers; the
          * harness row `val019_656x60`, reported and not scored until its criterion is set;
          * docs/reports/ecr002_val019_backstep.md, prompt 52) and VAL-020
          * (tests/test_impinging_jet.py: the impinging jet's loader, digitised data and readers
          * against a second computation; the harness row `val020_272x90`, reported and not scored
          * until its criterion is set; docs/reports/ecr002_val020_impinging_jet.md, prompt 55); the
          * momentum coupling (step 4): tests/test_viscosity_channel.py (developed flow under a
          * viscosity varying across the channel, against its integral, second order) and
          * tests/test_momentum.py::TestViscosityFaceRule, TestStressSource and
          * TestFieldPathAgainstTheProbe; VAL-024's decay clause
          * (tests/test_line_source.py::TestVal024, prompt 71: the solver's decay exponent of k in a
          * uniform stream within 0.1 of the model's own 1 / (C_e2 - 1); the harness rows
          * `val024_280x50` and `val024_560x100`)
         */
        @ReqMeta { status = RequirementStatus::accepted; kind = RequirementKind::designConstraint; }
    }

    requirement def <'REQ-S15'> REQ_S15 {
        doc /*
          * The turbulent kinetic energy and its dissipation rate shall be positive, k > 0 and eps >
          * 0, at every non-SOLID cell after every outer iteration.
         */
        doc rationale /*
          * The eddy viscosity is defined only then; ADR-012 C shows the scheme guarantees it,
          * without clipping. Added 2026-10-04 (ECR-002, accepted). Built for the step on a
          * prescribed field (ECR-002 step 1): KEpsilonModel.step raises PositivityError unless k
          * and eps are positive and finite at every non-SOLID cell; the coupled solve calls it
          * every outer iteration from step 6 (built, prompt 45), and stops on it naming the outer
          * iteration. The argument assumes corrected faces that close every cell: a pressure
          * correction stopped at its cap leaves them open, and the 48-row Couette run at 5,000
          * iterations raised it at outer iteration 6 (ADR-012 C's note of 2026-10-09).
         */
        doc verifiedBy /*
          * tests/test_coupled_solve.py::TestRefusals::test_a_positivity_error_names_the_outer_iteration;
          * every VAL-016 solve; tests/test_turbulence.py::TestPositivity (the Smith-Hutton field
          * and a random divergence-free field with production on, both variants and both advection
          * schemes, with the planted explicit decay as the control); the assertion in
          * KEpsilonModel.step; VAL-015 (tests/test_decaying_turbulence.py)
         */
        @ReqMeta { status = RequirementStatus::accepted; kind = RequirementKind::designConstraint; }
    }

    requirement def <'REQ-S16'> REQ_S16 {
        doc /*
          * With the turbulence model off, the NS solver shall reproduce VAL-001 and VAL-002, and
          * the transport solver its gate rows, bitwise.
         */
        doc rationale /*
          * The Phase 2 gate and the Phase 3 gate rows stand on these results. The obstacle wall
          * stencil (ADR-012 B) changes laminar results in rooms with obstacles, none of which has a
          * validated result. Added 2026-10-04 (ECR-002, accepted); checked at each ECR-002 step
          * that changes a solver. Step 1 changed the transport solver (its scheme moved to
          * scalar_scheme.py): every field the transport tests' solver returned, 20,649 of them over
          * 39 tests, the gate rows among them, hashed equal to main's, and a reordered diagonal sum
          * changed three hashes while every test passed (results/builder35/bitwise.md, rerun after
          * prompt 35b). Step 2 changed it again (the eddy_viscosity keyword): with no field the 43
          * step-taking tests of the seven transport files returned fields and budgets hashed equal
          * to main's at 4ece52f over 20,662 steps, and a field of zeros is bitwise the None path
          * (tests/test_solver_transport.py::TestEddyViscosityNoneAndZero; results/builder40/). Step
          * 4 changed the flow solver (prompt 43, 2026-10-08): with no field, `val001_80x40`,
          * `val001_80x40_stretched` and `val002_80x80` hash equal to the base (c7d88d91...,
          * 9838d632..., a8a61e28..., this machine) at commits A (69f5323) and B2 (8068a04), the
          * commit before the obstacle stencil and the last commit to change code (c673d2b after it
          * changed only docstrings); B1 (44719ab) was not measured, and the cases have no SOLID
          * cell for its stencil to act on
          * (`TestObstacleWallStencil::test_a_room_without_obstacles_has_no_obstacle_face`); a zero
          * eddy viscosity is bitwise the path without one, and the obstacle wall stencil changes
          * only rooms with SOLID cells. Retaken 2026-10-14 (prompt 54): multigrid became the
          * default pressure preconditioner, which changes every iterate, so the hashes of record
          * under the default are now f2e5b888cb269112, 4c79ffb9def55fbb and 95efc0123aaabc55
          * (commit 759b3ad, this machine, `docs/reports/multigrid_default.md`); the three above are
          * the diagonal's, kept, and the solver key `pressure_preconditioner: jacobi` reproduces
          * them bitwise. ADR-014 step 0b (prompts 61 and 61b, 2026-10-16) changed both solvers for
          * the equipment vents: the eleven flow hashes of record reproduce at e3ae27c
          * (`docs/reports/adr014_step0b.md`, section 4), and the transport tests run under
          * results/builder35/'s hash plugin at 776b36a return fields and budgets bitwise equal to
          * origin/main's (3a06c7d) in all 60 step-taking tests main has, over 45,004 steps; the
          * branch's six new vent tests have no counterpart
          * (`results/builder61b/gate_cmp_776b36a.txt`).
         */
        doc verifiedBy /*
          * Hashes of the VAL-001 and VAL-002 faces against main (from step 4; step 4's in its pull
          * request); tests/test_solver_staggered.py::TestEddyViscosity and
          * tests/test_momentum.py::TestFieldPathLimits (the None and zero paths); the transport
          * solver's returned fields hashed against main (step 1, results/builder35/; step 2,
          * results/builder40/); the transport gate tests unchanged
         */
        @ReqMeta { status = RequirementStatus::accepted; kind = RequirementKind::designConstraint; }
    }

    requirement def <'REQ-S17'> REQ_S17 {
        doc /*
          * Walls and obstacle faces shall be treated by the wall treatment ADR-012 B names (ADR-012
          * decision 3; ranked first: scalable wall functions, the law of the wall evaluated no
          * closer than the floor where it meets the linear law, y* = 11.53 for kappa 0.41 and E
          * 9.793).
         */
        doc rationale /*
          * y+ on the product mesh is about 7 to 70 (ADR-012 B). Added 2026-10-04 (ECR-002,
          * accepted). Step 4 (prompt 43, 2026-10-08) built two of its three parts: obstacle faces
          * take the domain edge's wall stencil (half-cell distance, wall value zero, Leonard's
          * boundary form in QUICK), and `MomentumPredictor.predict` takes the wall viscosity per
          * wall face, domain edges and obstacle faces, through `wall_mu`; the wall function that
          * fills it is step 6's. Step 6 (prompt 45, 2026-10-09) built the third:
          * `TurbulenceBoundary` in `src/turbulence.py`, the wall viscosity on every wall and
          * obstacle face, eps held and the production given in the wall cells, y*_0 computed from
          * kappa and E. Known limitation (ADR-012 C's note of 2026-10-09): the strain in the second
          * cell from a wall is overstated on every grid (du/dy 33% to 34% high, S^2 76% to 81%),
          * inflating k there and, by diffusion, in the core.
         */
        doc verifiedBy /*
          * VAL-016 (tests/test_turbulent_channel.py); tests/test_wall_functions.py (the wall
          * viscosity against its formula and equal to mu at y*_0, the floor from the constants, the
          * faces and cells that take a wall function, the wall cells' values, the corner rule under
          * reflection, the inflow values and the start; TestTurbulenceBoundaryValues, prompt 45b:
          * k_P the two cells' mean, y_P the half cell on a stretched mesh, the floor in the wall
          * viscosity and the production, each edge's own wall speed); the obstacle stencil and the
          * hook (step 4): tests/test_momentum.py::TestObstacleWallStencil,
          * TestObstacleStencilOnEverySide, test_solid_walls_solve_as_the_domain_edges,
          * test_an_obstacle_corner_face_adds_nothing_to_the_deferred_source and TestWallViscosity
         */
        @ReqMeta { status = RequirementStatus::accepted; kind = RequirementKind::designConstraint; }
    }

    requirement def <'REQ-S18'> REQ_S18 {
        doc /*
          * A fan-set outlet shall be a fixed-flow outlet segment (`fixed_flow_outlet`): an outward
          * normal velocity and zero tangential velocity in the flow solver, an outflow in the
          * concentration layer, not counted as inflow. A segment states its velocity or states
          * none; those that state none share what the stated ones leave of the discrete inflow at
          * one face velocity, so outflow equals inflow to rounding on any mesh. With no pressure
          * outlet in the configuration at least one fixed-flow outlet states none, and a remainder
          * that is not positive on the mesh is refused; with a pressure outlet, every fixed-flow
          * outlet states its velocity. A configuration with a fixed-flow outlet and no velocity
          * inlet is refused at load (Alex, 2026-10-08, prompt 42b): its make-up air would enter
          * through a pressure outlet. A pressure outlet keeps the zero-gradient copy, valid for
          * developed outflow normal to the face; a configuration whose outlet cells take sideways
          * flow drifts under it (GitHub issue 61), which is why the product's returns and hood are
          * fixed-flow outlets. Applies with the turbulence model on or off.
         */
        doc rationale /*
          * Amended 2026-10-08 (ECR-002 step 3 built, prompt 42; ADR-012 decision 1 amended by
          * Alex). As accepted on 2026-10-04 the requirement held a reversed pressure-outlet face at
          * zero normal velocity for the iteration; that rule is not built. The outlet probe
          * (`docs/reports/ecr002_step3_outlet_probe.md`, sections 7.3 and 7.7) measured the copy
          * rule at every open return failing the 40x15 ladder at Re 895 and 8,950 whether the
          * reversed faces are held shut or left open, and the pressure rising without end where
          * outlet cells take sideways flow (GitHub issue 61); fixed-flow outlets converge at both
          * rungs and leave the pressure still. The fan-set flows are also what the hardware does.
          * Added 2026-10-04 (ECR-002, accepted).
         */
        doc verifiedBy /*
          * VAL-001 and VAL-002 hash identically to the base (the hashes are in the pull request for
          * prompt 42 and reproduce with `docs/reports/probe42/` and the baseline report's section
          * 2.3 recipe); `tests/test_fixed_flow_outlet.py` (the configuration rules, the resolved
          * velocities on a channel, the staggered faces, the concentration faces) and
          * `tests/test_fixed_flow_product.py` (the balance to 1e-14 on four meshes, the hood's
          * exact velocity, the shared return velocity, the pin, the concentration faces); the
          * demonstrations of ECR-002 criterion 6 against probe arm D0
          * (`docs/reports/probe42/fixed42.py`)
         */
        @ReqMeta { status = RequirementStatus::accepted; kind = RequirementKind::capability; }
    }

    requirement def <'REQ-N04'> REQ_N04 {
        doc /*
          * Accuracy in time of the transient flow solve: under step halving on a fixed grid, the
          * time-accurate flow solve shall show the order of accuracy of its time scheme, second for
          * BDF2 and first for its implicit Euler control.
         */
        doc rationale /*
          * The cylinder's shedding period (VAL-022) is scored to 5%, and a time error that damps or
          * shifts the oscillation would pass for a spatial one; the order measured alone, where the
          * grid is fixed, separates them. Added 2026-10-18 (the orchestrator, prompt 68), replacing
          * the trace of VAL-023 under REQ-N02 that prompt 67b used as the nearest requirement.
         */
        doc verifiedBy /*
          * VAL-023 (tests/test_time_order.py)
         */
        @ReqMeta { status = RequirementStatus::accepted; kind = RequirementKind::designConstraint; }
    }

    /* --- Operating the room (migration slice 3, prompt 118): REQ-A01 to REQ-A05,
     * REQ-A07 --- */

    requirement def <'REQ-A01'> REQ_A01 {
        doc /*
          * The alert monitor shall read every sensor after every transport step and raise an alert
          * at the first step whose reading is at or above the class's threshold, the reading being
          * the channel's cumulative sum (REQ-A03), so that it adds no delay of its own to the
          * detection latency, whose resolution is the step.
         */
        doc rationale /*
          * Delayed detection defeats the purpose of monitoring. Reworded 2026-10-30 (ADR-015 G,
          * accepted by Alex): the earlier text, "detect threshold exceedance within one timestep of
          * occurrence", holds by construction when the monitor reads every step, so no test could
          * fail it. VAL-009 tests the alert's step against the first reading at or above threshold
          * (ADR-015 C). Reworded 2026-11-14 (prompt 81b): the reading is the channel's sum of its
          * class and every larger class, as REQ-A03 states and prompt 81 built; the one-step
          * resolution is unchanged.
         */
        doc verifiedBy /*
          * VAL-009
         */
        @ReqMeta { status = RequirementStatus::accepted; kind = RequirementKind::capability; }
    }

    requirement def <'REQ-A02'> REQ_A02 {
        doc /*
          * Sensor locations shall be configurable via the YAML configuration.
         */
        doc rationale /*
          * Enables comparison of sensor placement strategies without code changes.
         */
        doc verifiedBy /*
          * Unit test
         */
        @ReqMeta { status = RequirementStatus::accepted; kind = RequirementKind::capability; }
    }

    requirement def <'REQ-A03'> REQ_A03 {
        doc /*
          * Contamination thresholds shall be configurable per particle size class, either as a
          * mapping by size or as an ISO 14644-1 class number from which the loader computes the
          * limits by the standard's formula rounded to three significant figures; the product
          * file's Class 5 values are the test. Each threshold shall be compared as the standard's
          * cumulative limit, as a counter's channel reads it: the reading against class k's
          * threshold is the sum of class k and every class of a larger diameter (each class
          * standing for the particles nearest its size), so the largest class's channel is that
          * class alone.
         */
        doc rationale /*
          * Different size classes have different regulatory limits, and the standard's are
          * cumulative: Class 5 allows 3,520 particles per cubic metre at or above 0.5 um and, by
          * the formula, 29.3 at or above 5 um (3.52 million at 0.5 um is Class 8's limit; the
          * earlier rationale gave that figure for Class 5, corrected 2026-11-14). Reworded
          * 2026-10-30 (ADR-015 G, accepted by Alex): "following ISO 14644-1 classification limits"
          * is not testable without the formula (ADR-015 C). Amended 2026-11-14 (Alex's decision on
          * prompt 80's measurement, `docs/reports/cumulative_counts.md`; ADR-015 C's amendment,
          * built in prompt 81): the comparison is the cumulative one, which the code before it did
          * not make.
         */
        doc verifiedBy /*
          * Unit test: `tests/test_config.py` (the two forms); `tests/test_cumulative_counting.py`
          * (the channels formed, an alert, a map, the recovery and the frames' readers opening on
          * the sum exactly at the limit where no class alone reaches its own);
          * `tests/test_alert_latency.py` TestCumulativeMaps (a run's maps the channels of its own
          * fields, never later than each class's alone); `tests/test_io_manager.py`
          * TestCountingMarks (each group's counting read back by value, an older group's missing
          * mark read as per-class); `tests/test_placement.py` TestRank and TestAddAllClear (no
          * ranking or role search over two countings)
         */
        @ReqMeta { status = RequirementStatus::accepted; kind = RequirementKind::capability; }
    }

    requirement def <'REQ-A04'> REQ_A04 {
        doc /*
          * The monitor shall report detection latency per sensor per scenario: elapsed time from
          * event onset to first threshold exceedance at each sensor. The onset is the start of the
          * event that carries the contamination (a replacement with a concentration, a set that
          * gives a segment a concentration, a source, or the initial condition at t = 0); a sensor
          * never at or above threshold within the run reports no latency and the run's end.
         */
        doc rationale /*
          * Core metric for reactive monitoring. Answers "how fast do we know about a contamination
          * event?"
         */
        doc verifiedBy /*
          * Integration test: `tests/test_time_integration.py` (TestArrivalMaps, ADR-015 step 3: on
          * an 80x30 door opened twice, the run record's latencies from the monitor and from the
          * arrival maps at the sensors' cells agree bitwise and equal the stored sensor series'
          * rule); the rule on planted series in `tests/test_monitor.py`
         */
        @ReqMeta { status = RequirementStatus::accepted; kind = RequirementKind::capability; }
    }

    requirement def <'REQ-A05'> REQ_A05 {
        doc /*
          * The monitor's placement module shall score any set of sensor layouts over a set of
          * scenario run files by stated rules (worst case, mean, coverage within a stated time),
          * rank them, and search the stated candidate positions for the layout of a stated count
          * that is best under a rule, exact for one and two sensors and, over the units some
          * candidate reaches, for the worst-case rule at any count while some layout of the count
          * detects them all (when none does, the layout returned is the mean rule's and says so),
          * reproducible from the run files alone.
         */
        doc rationale /*
          * Core value of proactive design mode. Answers "where should sensors go?" Reworded
          * 2026-10-30 (ADR-015 G, accepted by Alex): "optimal" names no rule, so the requirement
          * states the rules and the search (ADR-015 D). Exactness restated as built 2026-11-03
          * (prompt 75b): the worst-case rule is exact at any count while some layout of the count
          * detects every unit some candidate reaches, and otherwise the layout is the mean rule's.
         */
        doc verifiedBy /*
          * Integration test: `tests/test_sensor_evaluation.py` (ADR-015 step 4: the door, the
          * breach and the dust release on 80x30, the units from the run files alone, the file's
          * four and the searched four scored over the same units and ranked, the searched no worse
          * under each rule, the free optimum bounding the mountable); the rules, the search against
          * brute force and the candidates on planted maps and a small mesh in
          * `tests/test_placement.py`
         */
        @ReqMeta { status = RequirementStatus::accepted; kind = RequirementKind::capability; }
    }

    requirement def <'REQ-A07'> REQ_A07 {
        doc /*
          * The placement module shall report, for a layout, each all-clear unit's layout clear
          * time, the room's clear time with the cell that sets it, and the premature interval
          * between them, frame-resolved with the frame spacing stated.
         */
        doc rationale /*
          * Added 2026-11-10 (Alex, the Phase 5 gate): a layout placed for detection can declare the
          * room clean while contamination remains elsewhere, by up to about a minute on the product
          * grid (the gate report's table C2). The search half of the gate report's proposal (a
          * stated number of all-clear sensors added to the detection layout) was not adopted: its
          * score counts only clearing early, so a cell that never clears scores perfectly, and the
          * all-clear sensor's position is carried open (ADR-015 D).
         */
        doc verifiedBy /*
          * `tests/test_placement.py`: TestClearTimes, TestClearScore and TestClearUnitsFromRuns
          * (the per-cell clear times, the layout's and the room's clear times, the premature
          * interval and the area fraction, read from run files, and, since prompt 81b, a run file
          * whose frames put a channel at its limit by the sum alone, so that `clear_units` reading
          * each class as its own channel fails)
         */
        @ReqMeta { status = RequirementStatus::accepted; kind = RequirementKind::capability; }
    }

    /* --- The compiled core and the product scripts (migration slice 4, prompt 119):
     * REQ-S06, REQ-V01 to REQ-V03, REQ-N02, REQ-N03 --- */

    requirement def <'REQ-S06'> REQ_S06 {
        doc /*
          * The flow solve's outer iteration and the transport march's step shall have a pure NumPy
          * reference implementation and a compiled implementation, a C++ core and later its CUDA
          * port, called from Python through a binding (nanobind, ADR-017 B), with the fields
          * resident in the core for a run. The NumPy reference shall remain in the codebase
          * permanently as the ground truth for equivalence testing (REQ-N03). *Restated 2026-11-16
          * (ADR-017 section I, accepted by Alex); the text of 2026-04-15 named the pressure
          * correction's inner loop, CUDA C++ and pybind11.*
         */
        doc rationale /*
          * NumPy reference validates physics independently of compiled code. The run profile
          * (prompt 84) bounds a port of the inner loops alone at 2.3 to 2.8 times on a run, so the
          * whole step moves (ADR-017 decision 2).
         */
        doc verifiedBy /*
          * Integration test: tests/test_core_parity.py and the Phase 6 end-to-end benchmark
          * (planned, ADR-017 J)
         */
        @ReqMeta { status = RequirementStatus::accepted; kind = RequirementKind::designConstraint; }
    }

    requirement def <'REQ-V01'> REQ_V01 {
        doc /*
          * The system shall produce animated visualizations of contamination evolution over time
          * for each scenario.
         */
        doc rationale /*
          * Primary portfolio deliverable. Visual demonstration of physics and system behavior.
         */
        doc verifiedBy /*
          * Manual review
         */
        @ReqMeta { status = RequirementStatus::accepted; kind = RequirementKind::capability; }
    }

    requirement def <'REQ-V02'> REQ_V02 {
        doc /*
          * Visualizations shall show one particle size channel in the air, and shall compare the
          * smallest and largest size classes by the share that deposits on surfaces.
         */
        doc rationale /*
          * Amended 2026-12-10 (Alex). The earlier text asked for the sizes' different spatial
          * patterns in the air; measured on the five product runs, the 0.1 and 5 um fields differ
          * there by a few percent in the release events and by up to about 20% in the clean-out's
          * trapped pocket, since the air carries both, and by two to three orders of magnitude in
          * what deposits.
         */
        doc verifiedBy /*
          * Manual review: `docs/reports/phase7_visualize.md` (prompt 109; the videos show the 0.5
          * um channel) and `docs/reports/phase7_deposition.png` (the deposited shares from the run
          * files' last budgets)
         */
        @ReqMeta { status = RequirementStatus::accepted; kind = RequirementKind::capability; }
    }

    requirement def <'REQ-V03'> REQ_V03 {
        doc /*
          * Visualizations shall overlay the configured and the searched sensor layouts, with status
          * indicators that change state when the channel shown reaches its threshold.
         */
        doc rationale /*
          * Connects the physics simulation to the monitoring system visually. Amended 2026-12-10
          * (Alex): the configured sensors detect none of the four release events, so they alone
          * would never change state there.
         */
        doc verifiedBy /*
          * Manual review: `docs/reports/phase7_visualize.md` (prompt 109);
          * `tests/test_visualize.py` (a sensor on at or above the channel's limit, read as the
          * channel's sum)
         */
        @ReqMeta { status = RequirementStatus::accepted; kind = RequirementKind::capability; }
    }

    requirement def <'REQ-N02'> REQ_N02 {
        doc /*
          * The solution shall demonstrate grid convergence at the expected order of accuracy when
          * the grid is refined.
         */
        doc rationale /*
          * Confirms numerical accuracy. Second-order scheme should reduce error by 4x when grid
          * spacing is halved.
         */
        doc verifiedBy /*
          * VAL-008
         */
        @ReqMeta { status = RequirementStatus::accepted; kind = RequirementKind::capability; }
    }

    requirement def <'REQ-N03'> REQ_N03 {
        doc /*
          * The compiled core (C++, and CUDA at its step) shall reproduce the NumPy reference at two
          * levels. (1) Each building block of ADR-017 section C, given identical inputs, shall
          * match the reference's output to 1e-12 relative to the output's largest magnitude (for a
          * sum, the sum of its terms' magnitudes; for a pseudo-inverse, its condition on the
          * operator's range times n eps, against an extended-precision referee), or bit for bit
          * where the core copies the reference's order of operations; an iterative block is
          * compared for the reference's iteration count, and the count of stop tests that differ is
          * reported apart; a chain of blocks is judged block by block, each given the same inputs,
          * and the chain's own differences are reported and judged at level 2 (amended 2026-11-25,
          * Alex). (2) A whole run shall agree with the reference's on the benchmark scenarios
          * within the noise band of ADR-017 section H: every decision output (detection latencies,
          * clear times, the layouts' ranking, the budget's verdict against REQ-T05) and every field
          * within the band's limits, read in its three tiers. Where single precision is used, (2)
          * applies unchanged. *Restated 2026-11-16 (ADR-017 section I, accepted by Alex); the text
          * of 2026-04-15 asked the CUDA inner loop for results identical to the reference, a
          * maximum absolute difference below 1e-10 on every output array.*
         */
        doc rationale /*
          * Verifies the Python-to-compiled interface is not introducing bugs through memory layout,
          * dtype, or indexing errors (level 1), and that the port changes no result the system
          * reports by more than the system's own error noise, measured (level 2;
          * `docs/reports/phase6_design.md`, section 2). The 2026-04-15 text's 1e-10 absolute on
          * every array cannot hold for a whole run: a stop that reads a reduction (ADR-013 C,
          * ADR-016) can end one iteration apart between two correct implementations, and an
          * absolute limit means nothing across fields whose scales differ by ten decades. A sum's
          * rounding scales with its terms' magnitudes, not its result, so a cancelling sum such as
          * ADR-016's leftover is compared on that scale (ADR-017 G).
         */
        doc verifiedBy /*
          * Planned: tests/test_core_parity.py (level 1, Phase 6 steps 2 to 5); the Phase 6
          * end-to-end benchmark (level 2, step 6). Now: tests/test_core_parity.py for
          * `reduce.pairwise_sum` (level 1, bitwise, Phase 6 step 1, prompt 86), for step 2's
          * blocks, the grid and the explicit flux (bitwise, prompt 87) and `implicit_step` (Jacobi
          * bitwise; CG for the reference's count, the differing counts recorded, prompt 88); level
          * 2 by `scripts/compare_runs.py` on the five product scenarios on 80x30 (prompt 96) and on
          * 320x120 with the probe's two 160x60 runs (prompts 97 and 97b,
          * `docs/reports/phase6_end_to_end.md`): every decision, every flow stop and every field in
          * ADR-017 H's first tier on all seven pairs, the limits unchanged on 320x120 and resting
          * there on ten times one flipped Jacobi stop's measured effect (Alex, 2026-11-27, ADR-017
          * H), the class fields on 320x120 read against the probe's spread and the flow fields and
          * sensor channels against the 320x120 spread, the comparator refusing a band whose spread
          * exceeds its limit (Alex, 2026-11-28); level 2 met (Phase 6 step 6)
         */
        @ReqMeta { status = RequirementStatus::accepted; kind = RequirementKind::designConstraint; }
    }

    /* --- Raised from obligations (Alex, 2026-12-11): REQ-T15 to REQ-T24, REQ-A08 --- */

    requirement def <'REQ-T15'> REQ_T15 {
        doc /*
         * A vent face shall carry its flux though it bounds a SOLID cell, book it in the budget's
         * inflow or outflow and deposit nothing; a recirculating discharge shall carry the
         * flux-weighted mean of what its intake draws from the field the step starts from, times
         * the fraction it passes.
         */
        doc rationale /*
         * Added 2026-12-11 (Alex); stated before only in SYSTEM.md section 4 and ADR-014 J.
         */
        doc verifiedBy /*
         * tests/test_solver_transport.py::TestVents;
         * tests/test_solver_transport.py::test_the_budget_books_every_vent_orientation_in_and_out;
         * tests/test_solver_transport.py::TestVentConditionRefusals;
         * tests/test_solver_transport.py::TestStretchedRecirculation;
         * tests/test_boundary_concentration.py::TestVents;
         * tests/test_scalar_scheme.py::test_a_vent_face_carries_the_inflow_in_and_the_room_cell_out
         */
        @ReqMeta { status = RequirementStatus::accepted; kind = RequirementKind::capability; }
    }

    requirement def <'REQ-T16'> REQ_T16 {
        doc /*
         * At a switch between intervals the class fields and the budgets shall be carried across
         * unchanged, and the transport shall read the new interval's faces, eddy viscosity,
         * conditions and sources.
         */
        doc rationale /*
         * Added 2026-12-11 (Alex); stated before only in SYSTEM.md section 4 and ADR-014.
         */
        doc verifiedBy /*
         * tests/test_time_integration.py::TestDoor::test_the_hand_over_carries_the_fields_and_budgets_unchanged;
         * tests/test_time_integration.py::TestDoor::test_two_states_solved_the_second_warm_and_reused
         */
        @ReqMeta { status = RequirementStatus::accepted; kind = RequirementKind::capability; }
    }

    requirement def <'REQ-T17'> REQ_T17 {
        doc /*
         * An interval's sources shall be the scenario's at its start, handed to the step so that
         * the budget books them in its source term, and a class with no active source shall be
         * stepped without one.
         */
        doc rationale /*
         * Added 2026-12-11 (Alex); stated before only in SYSTEM.md section 4 and ADR-014.
         */
        doc verifiedBy /*
         * tests/test_time_integration.py::TestTransportOnly::test_the_source_enters_the_source_slot_for_its_duration;
         * tests/test_solver_transport.py::TestSources
         */
        @ReqMeta { status = RequirementStatus::accepted; kind = RequirementKind::capability; }
    }

    requirement def <'REQ-T18'> REQ_T18 {
        doc /*
         * The march shall store a frame at step 0, every output_interval steps and at the last
         * step, with the budgets beside it, and every sensor's reading at every step, appended at
         * each frame and before each checkpoint.
         */
        doc rationale /*
         * Added 2026-12-11 (Alex); stated before only in SYSTEM.md section 4 and ADR-014 D.
         */
        doc verifiedBy /*
         * tests/test_time_integration.py::TestCleanOut::test_frames_and_budgets;
         * tests/test_time_integration.py::TestTransportOnly::test_end_to_end_on_the_kept_state;
         * tests/test_time_integration.py::TestTransportOnly::test_a_run_without_sensors_writes_its_frames_and_no_readings;
         * tests/test_alert_latency.py::TestScenarioRun::test_the_series_has_every_step_and_the_monitor_saw_each;
         * tests/test_io_manager.py::TestFrames::test_sensor_readings_are_appended_and_read_back
         */
        @ReqMeta { status = RequirementStatus::accepted; kind = RequirementKind::capability; }
    }

    requirement def <'REQ-T19'> REQ_T19 {
        doc /*
         * A march continued from its checkpoint shall be the uninterrupted march bit for bit, on
         * the plan the checkpoint was written on; a restart under a t_end at or before the
         * checkpoint's time shall be refused, and with no checkpoint the march shall run again from
         * step 0.
         */
        doc rationale /*
         * Added 2026-12-11 (Alex); stated before only in SYSTEM.md section 4 and ADR-014.
         */
        doc verifiedBy /*
         * tests/test_time_integration.py::TestRestart; tests/test_io_manager.py::TestMarchRestart;
         * tests/test_io_manager.py::TestCheckpoints::test_the_march_checkpoint_is_what_was_written
         */
        @ReqMeta { status = RequirementStatus::accepted; kind = RequirementKind::capability; }
    }

    requirement def <'REQ-T20'> REQ_T20 {
        doc /*
         * A kill of the run at any point shall leave the last checkpoint completed before it whole
         * and readable.
         */
        doc rationale /*
         * Added 2026-12-11 (Alex); stated before only in SYSTEM.md section 4 and ADR-014. The
         * file is built whole under a temporary name and moved over the old one, never written in
         * place.
         */
        doc verifiedBy /*
         * tests/test_io_manager.py::TestCrashSafety;
         * tests/test_io_manager.py::TestCheckpoints::test_the_two_checkpoints_keep_each_other
         */
        @ReqMeta { status = RequirementStatus::accepted; kind = RequirementKind::capability; }
    }

    requirement def <'REQ-T21'> REQ_T21 {
        doc /*
         * A restart under a changed configuration shall be refused, naming the first key that
         * differs, unless only the keys and sections a continuation may change differ.
         */
        doc rationale /*
         * Added 2026-12-11 (Alex); stated before only in SYSTEM.md section 4 and ADR-014.
         */
        doc verifiedBy /*
         * tests/test_io_manager.py::TestRestartRefusals; tests/test_io_manager.py::TestRestartHash
         */
        @ReqMeta { status = RequirementStatus::accepted; kind = RequirementKind::capability; }
    }

    requirement def <'REQ-T22'> REQ_T22 {
        doc /*
         * After a restart the run file shall hold each frame, reading and sweep count once, and the
         * continued run's alert table and recovery outputs alone.
         */
        doc rationale /*
         * Added 2026-12-11 (Alex); stated before only in SYSTEM.md section 4 and ADR-014. Rows
         * after the checkpoint's step are dropped before the march writes them again.
         */
        doc verifiedBy /*
         * tests/test_io_manager.py::TestFrames::test_discard_after_keeps_what_the_checkpoint_covers;
         * tests/test_io_manager.py::TestSweepCounts::test_discard_after_trims_the_counts_with_the_readings;
         * tests/test_io_manager.py::TestSweepCounts::test_discard_march_drops_the_counts;
         * tests/test_io_manager.py::TestAlerts::test_the_discards;
         * tests/test_io_manager.py::TestArrival::test_the_discards;
         * tests/test_io_manager.py::TestRecovery::test_discards_leave_it_alone
         */
        @ReqMeta { status = RequirementStatus::accepted; kind = RequirementKind::capability; }
    }

    requirement def <'REQ-T23'> REQ_T23 {
        doc /*
         * A clean-out's recovery outputs shall be updated every step from the same channel
         * readings, carried in the checkpoint, and written at the end; with a hold time the run
         * shall stop once the room has held within specification that long.
         */
        doc rationale /*
         * Added 2026-12-11 (Alex); stated before only in SYSTEM.md section 4 and ADR-014 C.
         */
        doc verifiedBy /*
         * tests/test_time_integration.py::TestRecoveryTracker;
         * tests/test_time_integration.py::TestCleanOut; tests/test_io_manager.py::TestRecovery
         */
        @ReqMeta { status = RequirementStatus::accepted; kind = RequirementKind::capability; }
    }

    requirement def <'REQ-T24'> REQ_T24 {
        doc /*
         * The march shall store each class's sweep count and cap flag at every step from step 1,
         * with each chunk of readings; a file written before the group shall read as counts
         * unknown, and a restart of one shall not start the group.
         */
        doc rationale /*
         * Added 2026-12-11 (Alex); stated before only in SYSTEM.md section 4 and ADR-018.
         */
        doc verifiedBy /*
         * tests/test_io_manager.py::TestSweepCounts;
         * tests/test_time_integration.py::TestSweepCounts
         */
        @ReqMeta { status = RequirementStatus::accepted; kind = RequirementKind::designConstraint; }
    }

    requirement def <'REQ-A08'> REQ_A08 {
        doc /*
         * With sensors the monitor shall read every sensor at step 0 and after every step, its
         * readings shall be the ones the run file stores, and its alert table shall be written
         * whole with each append of them; its state shall ride in the checkpoint, so that a restart
         * continues an open alert.
         */
        doc rationale /*
         * Added 2026-12-11 (Alex); stated before only in SYSTEM.md section 4 and ADR-015 C, D.
         */
        doc verifiedBy /*
         * tests/test_alert_latency.py::TestScenarioRun::test_the_stored_readings_are_the_frames_cell_values;
         * tests/test_alert_latency.py::TestScenarioRun::test_the_alert_table_is_the_one_the_sensor_series_implies;
         * tests/test_alert_latency.py::TestRestart; tests/test_monitor.py::TestState;
         * tests/test_io_manager.py::TestAlerts
         */
        @ReqMeta { status = RequirementStatus::accepted; kind = RequirementKind::capability; }
    }

    /* --- Decision tools (Alex, 2026-12-11; REQ-D08 2026-12-15; REQ-D09 2026-12-30): REQ-D01 to REQ-D09 --- */

    requirement def <'REQ-D01'> REQ_D01 {
        doc /*
         * For the normal operation flow state, the tool shall hold, for a release of the equipment
         * dust scenario's source at each spot of a lattice over the air (spacing configurable), from
         * forward runs of the product transport carrying all five particle classes: the configured
         * channel's reading at every candidate sensor spot of the mountable set, sufficient to give
         * the first time it reaches any level in a stated range; and the last time any air cell's
         * channel reading was at or above each level in that range.
         */
        doc rationale /*
         * One batch of forward runs answers coverage, backtracking and clean time. Transport is
         * linear in the amount released and the clean supply carries no concentration, so a record
         * per unit release serves every release size. Backward maps were good to a factor of 2 in
         * prompt 110; forward runs are the product transport itself. Added 2026-12-11 (Alex).
         */
        doc verifiedBy /*
         * test (linearity: a spot run at two release sizes gives readings in their ratio; a spot at a
         * prompt 110 release position reproduces that run's stored readings at its sensors);
         * inspection (the record's contract in the model).
         */
        @ReqMeta { status = RequirementStatus::accepted; kind = RequirementKind::capability; }
    }

    requirement def <'REQ-D02'> REQ_D02 {
        doc /*
         * A sensor shall count as detecting a release when the channel's rise above the steady
         * background at its spot reaches the noise floor. The floor, in particles per cubic metre,
         * shall be configurable, its default the ISO 14644-1 (Annex A.4.4) count of 20 particles in
         * one sample at the configured counter flow rate and sample time, 28.3 L/min and 60 s by
         * default.
         */
        doc rationale /*
         * The floor is set by counting statistics, so it is tied to the counter's sampled volume.
         * Semiconductor users work well below the default and set their own. Added 2026-12-11 (Alex).
         */
        doc verifiedBy /*
         * analysis (the default's arithmetic); test (detection at, just below and just above the
         * floor).
         */
        @ReqMeta { status = RequirementStatus::accepted; kind = RequirementKind::capability; }
    }

    requirement def <'REQ-D03'> REQ_D03 {
        doc /*
         * For any set of sensors from the mountable set, the tool shall report the weighted share of
         * release spots whose release some sensor detects, and each detected spot's detection time,
         * with the release size, the floor, the region weights and an optional time budget set by the
         * user. Weights shall be uniform over the release spots unless the user weights regions.
         */
        doc rationale /*
         * Prompt 110 showed a layout searched for one release detects few others; coverage is judged
         * over the releases the user considers likely. Added 2026-12-11 (Alex).
         */
        doc verifiedBy /*
         * test (against an independent count on a synthetic record and on the 80x30 batch).
         */
        @ReqMeta { status = RequirementStatus::accepted; kind = RequirementKind::capability; }
    }

    requirement def <'REQ-D04'> REQ_D04 {
        doc /*
         * For a sensor count, the tool shall propose a layout from the mountable set chosen greedily
         * for coverage, report its coverage at each added sensor, and report it beside any layout the
         * user gives. No layout is proposed with a sensor on a machine's vent: a point within the
         * placement's standoff of an opening in a machine's face is not a candidate.
         */
        doc rationale /*
         * Greedy is a stated heuristic, not an optimum; the page shows the user's own layout against
         * it. Added 2026-12-11 (Alex). Amended 2026-12-30 (Alex; prompt 124): the sentence on
         * machines' vents, where a sensor would read the machine's own air.
         */
        doc verifiedBy /*
         * test.
         */
        @ReqMeta { status = RequirementStatus::accepted; kind = RequirementKind::capability; }
    }

    requirement def <'REQ-D05'> REQ_D05 {
        doc /*
         * Given the sensors that detected a release and their detection times, the tool shall show
         * every release spot consistent with them within a timing tolerance, for some release time
         * and some release size in the user's range, such that the sensors that did not detect would
         * not have detected by the last detection time.
         */
        doc rationale /*
         * Release time and size are unknown to an operator; only differences of detection times and
         * the silent sensors carry the position. Added 2026-12-11 (Alex).
         */
        doc verifiedBy /*
         * test (a known release recovered in the consistent set; a plant that ignores the silent
         * sensors fails).
         */
        @ReqMeta { status = RequirementStatus::accepted; kind = RequirementKind::capability; }
    }

    requirement def <'REQ-D06'> REQ_D06 {
        doc /*
         * For a release at any spot of the lattice and a release size, the tool shall report the time
         * from the release's start after which every air cell's channel stays below the class limit
         * to the run's end, the run continuing at least the hold time past it; a spot not clean by
         * then shall be reported as longer than the run allows.
         */
        doc rationale /*
         * Clean means the whole room, not the sensors (Alex, 2026-12-11). The clean-out's own stop
         * rule reads sensors (REQ-T23); this one reads every air cell. Added 2026-12-11 (Alex).
         */
        doc verifiedBy /*
         * test (against an independent scan of a stored room maximum series).
         */
        @ReqMeta { status = RequirementStatus::accepted; kind = RequirementKind::capability; }
    }

    requirement def <'REQ-D07'> REQ_D07 {
        doc /*
         * The page shall compute REQ-D03 to REQ-D06 in the browser from the release records, shall
         * give the Python reference's answers on the same records within a stated float tolerance,
         * and shall load nothing from the network.
         */
        doc rationale /*
         * The user moves sensors, weights, size and floor and sees the answer change; the arithmetic
         * is pinned to the tested reference. Nothing leaves the machine. Added 2026-12-11 (Alex).
         */
        doc verifiedBy /*
         * test (parity in Node on the shipped records); inspection (no network reference in the
         * page). Built in prompt 113.
         */
        @ReqMeta { status = RequirementStatus::accepted; kind = RequirementKind::designConstraint; }
    }

    requirement def <'REQ-D08'> REQ_D08 {
        doc /*
         * The tool shall hold release records for each configured room, each judged against its own
         * ISO 14644-1 class, and the page shall answer the four questions for any configured room
         * and compare two rooms side by side only on measures that mean the same in both: the share
         * of simulated releases a layout of a given count detects, and the time for the whole room to
         * fall back below its own class limit, with the share of releases that never exceeded it
         * shown beside.
         */
        doc rationale /*
         * Most clean rooms are ordinary rooms converted, with mixing supply and wall returns, not
         * purpose-built unidirectional rooms (Alex, 2026-12-15). A comparison on raw concentrations
         * across rooms of different classes would mislead. Added 2026-12-15 (Alex). Waiting on
         * a second room: the adapted room is parked until 3D (Alex, 2026-12-16), and its case
         * VC-D08 is pending on it. Until 2026-12-28 the first measure read "the share of likely
         * releases"; no release spot is likelier than another by default (Alex, 2026-12-28).
         */
        doc verifiedBy /*
         * test (records of two rooms read by the reference and the page; the comparison's measures
         * equal the reference's for each room); inspection (the page names each room's class).
         */
        @ReqMeta {
            status = RequirementStatus::deferred;
            kind = RequirementKind::capability;
            deferredTo = "Phase 8: comparing two rooms waits for a second room whose flow settles";
        }
    }

    requirement def <'REQ-D09'> REQ_D09 {
        doc /*
         * For a stated list of room states, the tool shall propose one sensor layout chosen over all
         * of them, and shall report for each state the share it detects, beside the share of the
         * layout chosen for normal running. A state whose flow does not stop by the stopping rule
         * shall be named and given no share. A share from the quick estimate shall be labelled an
         * estimate.
         */
        doc rationale /*
         * A layout chosen for normal running can lose much of its share when something fails, and an
         * owner can name the failures the building must ride out: a blocked return, a fan off, a
         * filter out. The tool protects against the failures listed and promises nothing about
         * others. Added 2026-12-30 (Alex; prompt 126).
         */
        doc verifiedBy /*
         * test (the estimate against the full batches in three rooms by the stated gate, a planted
         * defect failing it; the dust it carries conserved; the choice against every pair on a small
         * case; an unsettled flow refused; the report's shares regenerated from the records).
         */
        @ReqMeta { status = RequirementStatus::accepted; kind = RequirementKind::capability; }
    }

    /* --- Usability (Alex, 2026-12-14; REQ-U05 2027-01-01): REQ-U01 to REQ-U05 --- */

    requirement def <'REQ-U01'> REQ_U01 {
        doc /*
         * Each of the four answers shall be stated on the page as one plain sentence carrying its
         * number and unit, above the map that supports it (for example: "These 4 sensors detect N%
         * of simulated releases. The best 4 detect M%.", with the numbers the page computes).
         */
        doc rationale /*
         * The reader acts on the number; the map is the evidence. A director should not have to read
         * a colour scale to get the answer. Added 2026-12-14 (Alex). Until 2026-12-28 the example
         * read "N% of likely releases"; no release spot is likelier than another by default (Alex,
         * 2026-12-28).
         */
        doc verifiedBy /*
         * inspection (by a reader who did not build the page: each sentence read against the
         * reference's value for the page's default state).
         */
        @ReqMeta { status = RequirementStatus::accepted; kind = RequirementKind::capability; }
    }

    requirement def <'REQ-U02'> REQ_U02 {
        doc /*
         * Every input that sets an answer (release size, noise floor, time budget, region weights,
         * timing tolerance, the flow state, the 2D slice, the 10 minute cap) shall be visible beside
         * the answers with its current value, its default, and where the default comes from.
         */
        doc rationale /*
         * A number without its assumptions invites the wrong decision; the floor's default is the ISO
         * 14644-1 counting rule and the reader should see that. Added 2026-12-14 (Alex).
         */
        doc verifiedBy /*
         * inspection.
         */
        @ReqMeta { status = RequirementStatus::accepted; kind = RequirementKind::capability; }
    }

    requirement def <'REQ-U03'> REQ_U03 {
        doc /*
         * An answer that rests on a spot that reached the cap, or on a level outside the records'
         * range, shall say so in words ("longer than 10 minutes"; "outside the range the runs
         * cover"), never as a number that reads as measured.
         */
        doc rationale /*
         * 33 of 422 spots did not clear within the cap. Shown as 590 s they would read as a clean
         * time. Added 2026-12-14 (Alex).
         */
        doc verifiedBy /*
         * test (the page's output for a capped spot and for an out-of-range level).
         */
        @ReqMeta { status = RequirementStatus::accepted; kind = RequirementKind::capability; }
    }

    requirement def <'REQ-U04'> REQ_U04 {
        doc /*
         * The page shall open from a single folder in a current desktop browser, double-clicked or
         * served from the website, with nothing installed and no network, and shall show the updated
         * answers within 1 s of any change of a control, on Alex's machine, for the product records.
         */
        doc rationale /*
         * A tool the reader cannot open, or that lags, is not used. The 1 s bound is what keeps
         * moving a sensor feel like moving a sensor. Added 2026-12-14 (Alex).
         */
        doc verifiedBy /*
         * demonstration (timed on Alex's machine, the slowest control, recorded).
         */
        @ReqMeta { status = RequirementStatus::accepted; kind = RequirementKind::capability; }
    }

    requirement def <'REQ-U05'> REQ_U05 {
        doc /*
         * Where the page or a report quotes the coverage of a layout the tool chose, the share
         * measured on releases kept out of the choice shall come first. A share measured on the
         * releases used to choose the layout shall be labelled as such.
         */
        doc rationale /*
         * The headline was 59.2, 50.2 and 46.9 percent before anyone scored a layout on releases it
         * had not seen. Added 2027-01-01 (Alex; prompt 128). Reports written before it are records
         * and keep their text.
         */
        doc verifiedBy /*
         * test (the page: the share on unseen releases first at the settings the records hold one
         * for, the label everywhere else); inspection (the README and the reports).
         */
        @ReqMeta { status = RequirementStatus::accepted; kind = RequirementKind::capability; }
    }

    /* --- Records and presentation (Alex, 2026-12-16): REQ-V04, convergence on record --- */

    requirement def <'REQ-V04'> REQ_V04 {
        doc /*
         * Each flow solve shall keep in its run file its residuals at every outer iteration, its
         * stopping reason and the values its stopping rule read, so that its convergence can be
         * plotted and checked from the record.
         */
        doc rationale /*
         * the 80x30 adapted-room record (prompt 114, T12) could state only the final residual; the
         * website's convergence plots need the history (Alex, 2026-12-16). Added 2026-12-16 (Alex).
         */
        doc verifiedBy /*
         * test, pending: its case is built by the prompt that builds the flow slice
         * (docs/model_migration/logical_layer.md).
         */
        @ReqMeta { status = RequirementStatus::accepted; kind = RequirementKind::capability; }
    }

    /* --- Obligations --- */

    requirement def <'OBL-T01-1'> OBL_T01_1 {
        doc /*
         * The transport solver shall leave the field it is handed unmodified and return a new field
         * shaped on the mesh, float64 and contiguous, with every SOLID cell zero.
         */
        @ObligationMeta {
            source = "SYSTEM.md 4 solver_transport.py (solve_timestep); 3.2 solver_transport.py";
        }
    }

    requirement def <'OBL-T01-2'> OBL_T01_2 {
        doc /*
         * A face between a SOLID cell and one that is not, and a domain face behind a SOLID edge cell,
         * shall carry no advective flux whatever velocity it holds, and nothing shall diffuse across
         * it.
         */
        @ObligationMeta {
            source = "SYSTEM.md 4 solver_transport.py (first paragraph)";
        }
    }

    requirement def <'OBL-T01-3'> OBL_T01_3 {
        doc /*
         * At a domain face the advective flux shall carry the inlet's concentration where it enters,
         * placed at the face, and the adjacent cell's value where it leaves; a far-upstream node in a
         * SOLID cell shall read as the upstream value.
         */
        @ObligationMeta {
            source = "SYSTEM.md 4 solver_transport.py (first paragraph); 4 scalar_scheme.py (advective_flux); 3.2 scalar_scheme.py";
        }
    }

    requirement def <'OBL-T01-4'> OBL_T01_4 {
        doc /*
         * The transport solver shall read the settling velocity and the diffusion coefficient of the
         * particle properties and the face conditions of the boundary, and nothing else of either, so
         * that a validation case may hand it objects that answer those calls alone.
         */
        @ObligationMeta {
            source = "SYSTEM.md 4 solver_transport.py (TransportSolver.__init__); 3.2 solver_transport.py";
        }
    }

    requirement def <'OBL-T01-5'> OBL_T01_5 {
        doc /*
         * The transport solver shall refuse face conditions that are not shaped on the mesh, are not
         * of the element types the boundary's contract names, or hold a value that is not finite or a
         * negative inflow or deposition velocity.
         */
        @ObligationMeta {
            source = "SYSTEM.md 4 solver_transport.py (TransportSolver.__init__); 3.2 boundary_concentration.py";
        }
    }

    requirement def <'OBL-T03-1'> OBL_T03_1 {
        doc /*
         * The class's settling velocity shall be subtracted from the vertical face velocity on the
         * faces the settling mask marks and nowhere else; every other horizontal face shall remove
         * through its deposition velocity once.
         */
        @ObligationMeta {
            source = "SYSTEM.md 4 solver_transport.py (first paragraph); 3.2 particles.py";
        }
    }

    requirement def <'OBL-T03-2'> OBL_T03_2 {
        doc /*
         * The settling mask shall mark exactly the horizontal faces between two cells that are not
         * SOLID, and the domain's top and bottom faces where an opening carries flow through them;
         * never a wall face, a face of an obstacle or a vent's face. Known limit: no settling flux
         * crosses a vent, whose recirculating pair balances on the flow alone; the audit estimates
         * the flux this leaves out at 0.06 to 0.17% (AUD-30; amended 2026-12-20, prompt 122).
         */
        @ObligationMeta {
            source = "SYSTEM.md 4 boundary_concentration.py (ConcentrationFaces); 3.2 boundary_concentration.py";
        }
    }

    requirement def <'OBL-T05-1'> OBL_T05_1 {
        doc /*
         * Each step shall book the implicit solve's leftover as the budget's own term, so that with
         * every term booked the budget closes to rounding.
         */
        @ObligationMeta {
            source = "SYSTEM.md 4 solver_transport.py (the conservation budget; MassBudget)";
        }
    }

    requirement def <'OBL-T05-2'> OBL_T05_2 {
        doc /*
         * Each step's implicit solve shall stop only when its leftover is within leftover_share times
         * conservation_limit times the class's particles supplied, with the step's inflow and source
         * booked, times dt over t_end.
         */
        @ObligationMeta {
            source = "SYSTEM.md 4 solver_transport.py (the conservation budget; solve_timestep)";
        }
    }

    requirement def <'OBL-T05-3'> OBL_T05_3 {
        doc /*
         * A step that takes a class's accumulated leftover to conservation_limit times its particles
         * supplied shall be refused, and the run shall end with exit code 1 and its run file and
         * checkpoint as the last writes left them.
         */
        @ObligationMeta {
            source = "SYSTEM.md 4 solver_transport.py (ConservationBreachError); 4 time_integration.py (FlowNotConvergedError's note); 3.2 solver_transport.py";
        }
    }

    requirement def <'OBL-T05-4'> OBL_T05_4 {
        doc /*
         * The leftover the implicit solve reports shall be the step times the summed residual of the
         * field it returns, formed once the largest-residual test holds; without a bound the stop
         * shall be that test alone, bit for bit.
         */
        @ObligationMeta {
            source = "SYSTEM.md 4 scalar_scheme.py (ImplicitResult; implicit_step); 3.2 scalar_scheme.py";
        }
    }

    requirement def <'OBL-T05-5'> OBL_T05_5 {
        doc /*
         * Only the transport solver shall write a budget; a restart shall hand back whole the totals
         * its checkpoint carried, and budgets written before the leftover was booked shall be refused.
         */
        @ObligationMeta {
            source = "SYSTEM.md 4 solver_transport.py (budget; restore_budgets); 3.2 solver_transport.py";
        }
    }

    requirement def <'OBL-T05-6'> OBL_T05_6 {
        doc /*
         * Every check of a step's arguments shall run before any arithmetic, so that a refused call
         * leaves the budget untouched.
         */
        @ObligationMeta {
            source = "SYSTEM.md 4 solver_transport.py (solve_timestep)";
        }
    }

    requirement def <'OBL-T05-7'> OBL_T05_7 {
        doc /*
         * The run file shall store a budget's terms by name and read a file's rows by the terms the
         * file names, so that a file written before the leftover's column reads with the leftover
         * unknown.
         */
        @ObligationMeta {
            source = "SYSTEM.md 4 io_manager.py (write_frame; read_frames; BUDGET_TERMS); 3.2 io_manager.py";
        }
    }

    requirement def <'OBL-T09-1'> OBL_T09_1 {
        doc /*
         * At every wall face, domain and SOLID-adjacent, the concentration boundary shall give the
         * class's deposition velocity for the face's surface: the edge's own unless the wall segment
         * names another, an obstacle's top a floor, its underside a ceiling and its sides walls, and
         * zero on a surface named none.
         */
        @ObligationMeta {
            source = "SYSTEM.md 4 boundary_concentration.py (faces_for); 3.2 boundary_concentration.py";
        }
    }

    requirement def <'OBL-T09-2'> OBL_T09_2 {
        doc /*
         * A settling velocity shall be positive downward and a deposition velocity non-negative, and
         * the floor's deposition velocity shall include settling, which the transport solver does not
         * add again.
         */
        @ObligationMeta {
            source = "SYSTEM.md 3.2 particles.py";
        }
    }

    requirement def <'OBL-T10-1'> OBL_T10_1 {
        doc /*
         * An inlet's inward flux shall carry its configured concentration, times one minus the class's
         * HEPA efficiency when the segment is filtered, and zero with no concentration key; an outlet
         * shall carry nothing in.
         */
        @ObligationMeta {
            source = "SYSTEM.md 4 boundary_concentration.py (faces_for)";
        }
    }

    requirement def <'OBL-T12-1'> OBL_T12_1 {
        doc /*
         * The face value shall lie between the values of the two cells the face separates, and shall
         * be the upstream cell's where the downstream difference is zero, so that a uniform field
         * takes its own value on every face.
         */
        @ObligationMeta {
            source = "SYSTEM.md 4 scalar_scheme.py (limited_face_values); 3.2 scalar_scheme.py";
        }
    }

    requirement def <'OBL-T12-2'> OBL_T12_2 {
        doc /*
         * The implicit solve shall return a non-negative field for a non-negative starting field at
         * any step, uniform or per cell, and at its sweep cap; the transport solver shall ask for the
         * Jacobi method, whose iterates keep the sign.
         */
        @ObligationMeta {
            source = "SYSTEM.md 4 scalar_scheme.py (implicit_step); 3.2 scalar_scheme.py";
        }
    }

    requirement def <'OBL-N01-1'> OBL_N01_1 {
        doc /*
         * The march shall take every class at one step, the smallest stable step over the classes on
         * the interval's faces, and shall divide each interval into the fewest equal steps no larger,
         * the last on the switch exactly.
         */
        @ObligationMeta {
            source = "SYSTEM.md 4 time_integration.py (run; plan_interval; IntervalPlan); 3.2 time_integration.py";
        }
    }

    requirement def <'OBL-A06-1'> OBL_A06_1 {
        doc /*
         * The march shall hand the monitor fields already made read-only, the initial fields included,
         * and the monitor and the arrival tracker shall leave a field they are handed bit for bit as
         * it was.
         */
        @ObligationMeta {
            source = "SYSTEM.md 4 time_integration.py (run, with sensors); 4 monitor.py (update)";
        }
    }

    requirement def <'OBL-S12.1-1'> OBL_S12_1_1 {
        doc /*
         * The concentration boundary shall derive each face's condition from the velocity type the
         * shared registry gives, so that the velocity layer and the concentration layer agree on which
         * faces are inlets, outlets and walls.
         */
        @ObligationMeta {
            source = "SYSTEM.md 4 boundary_concentration.py (first paragraph); 3.2 boundary_concentration.py";
        }
    }

    requirement def <'OBL-S15-1'> OBL_S15_1 {
        doc /*
         * A cell held in the implicit solve shall keep its value exactly and its neighbours shall read
         * it; a conjugate-gradient solve that reaches its cap, or leaves a value at or below zero in a
         * cell it solves for, shall be discarded and solved by Jacobi from the same start.
         */
        @ObligationMeta {
            source = "SYSTEM.md 4 scalar_scheme.py (implicit_step); 3.2 scalar_scheme.py";
        }
    }

    requirement def <'OBL-S16-1'> OBL_S16_1 {
        doc /*
         * A step called without an eddy viscosity field, or with a field of zeros, shall be the
         * laminar step bit for bit.
         */
        @ObligationMeta {
            source = "SYSTEM.md 4 solver_transport.py (solve_timestep); 3.2 solver_transport.py";
        }
    }

    requirement def <'OBL-A01-1'> OBL_A01_1 {
        doc /*
         * An alert shall open at the first channel reading at or above its threshold and close at the
         * first below; the alerts shall be listed closed then open, each by its opening step, class
         * and the sensor's place.
         */
        @ObligationMeta {
            source = "SYSTEM.md 4 monitor.py (AlertMonitor.update; alerts); 3.2 monitor.py";
        }
    }

    requirement def <'OBL-A01-2'> OBL_A01_2 {
        doc /*
         * The update from a step's readings, and from a march call's rows at once, shall open and
         * close the alerts the update from the fields would and leave the same state bit for bit, with
         * the same refusals at the same row.
         */
        @ObligationMeta {
            source = "SYSTEM.md 4 monitor.py (update_from_readings; update_from_chunk); 3.2 monitor.py";
        }
    }

    requirement def <'OBL-A02-1'> OBL_A02_1 {
        doc /*
         * A sensor shall read the cell that contains it, the one below or to the left of it when it
         * sits on a face, and a sensor in a SOLID cell shall be refused.
         */
        @ObligationMeta {
            source = "SYSTEM.md 4 monitor.py (sensor_cells); 4 time_integration.py (sensor_cells); 3.2 monitor.py";
        }
    }

    requirement def <'OBL-A03-1'> OBL_A03_1 {
        doc /*
         * A channel's reading shall be the sum of its class and every class of a larger diameter, and
         * the monitor, the arrival maps and the recovery shall compare that sum with the threshold.
         */
        @ObligationMeta {
            source = "SYSTEM.md 4 monitor.py (update; channel_sums); 4 time_integration.py (prompt 81); 3.2 monitor.py";
        }
    }

    requirement def <'OBL-A03-2'> OBL_A03_2 {
        doc /*
         * A record that compares concentrations with the thresholds shall state how it was counted; a
         * group written without the mark shall read as per class, and a checkpoint whose maps carry no
         * counting mark shall be refused.
         */
        @ObligationMeta {
            source = "SYSTEM.md 4 io_manager.py (COUNTING_ATTR; read_alerts; read_arrival); 3.2 io_manager.py";
        }
    }

    requirement def <'OBL-A04-1'> OBL_A04_1 {
        doc /*
         * The monitor's latencies and the arrival maps shall keep one rule (the first reading at or
         * after the onset at or above the threshold, an alert open at the onset counting as the onset,
         * no cut at the next onset), so that they agree at the sensors to the step.
         */
        @ObligationMeta {
            source = "SYSTEM.md 4 monitor.py (latencies; ArrivalTracker; the closing paragraphs); 3.2 monitor.py";
        }
    }

    requirement def <'OBL-A04-2'> OBL_A04_2 {
        doc /*
         * One list shall say which events carry contamination and when each starts: an initial
         * condition at 0, a source, a replacement with a concentration and a set that gives a segment
         * one, each at the start of the first interval it is active over.
         */
        @ObligationMeta {
            source = "SYSTEM.md 4 monitor.py (carries_contamination; contaminating_events); 3.2 monitor.py";
        }
    }

    requirement def <'OBL-A04-3'> OBL_A04_3 {
        doc /*
         * Every run shall keep the arrival maps, updated at step 0 and after every step, carry them in
         * its checkpoint, and write them to the run file at each checkpoint and at the end; a restart
         * shall rewrite them from its checkpoint before it continues.
         */
        @ObligationMeta {
            source = "SYSTEM.md 4 time_integration.py (run, every run); 4 monitor.py (ArrivalTracker)";
        }
    }

    requirement def <'OBL-V01-1'> OBL_V01_1 {
        doc /*
         * The run file's transport group shall keep the animation history's keys (steps, times and one
         * stack of fields per class), so that the visualisation reads one format.
         */
        @ObligationMeta {
            source = "SYSTEM.md 4 solver_transport.py (FieldHistory); 3.2 io_manager.py; 3.2 solver_transport.py";
        }
    }

    /* --- The foundation's obligations (prompt 116) --- */

    requirement def <'OBL-C01-1'> OBL_C01_1 {
        doc /*
         * The solver block's accepted keys shall be one ordered list, and the harness shall record
         * every row's parameters from it, so that a key added to the block is in every row.
         */
        @ObligationMeta {
            source = "SYSTEM.md 4 config.py (SimConfig, SOLVER_KEYS); 3.2 config.py";
        }
    }

    requirement def <'OBL-C01-2'> OBL_C01_2 {
        doc /*
         * A field added to, changed in or removed from the configuration shall be handled by every
         * part that reads it: no part reads a field that no longer exists, and none ignores a new
         * field it should use.
         */
        @ObligationMeta {
            source = "SYSTEM.md 3.2 config.py";
        }
    }

    requirement def <'OBL-C01-3'> OBL_C01_3 {
        doc /*
         * The names a key may take (the advection schemes, the pressure preconditioners, the
         * stopping rules, the deposition and mount surfaces, the placement rules, the backends)
         * and the bounds on its values shall be the configuration module's constants, which the
         * parts import and never restate.
         */
        @ObligationMeta {
            source = "SYSTEM.md 3.2 config.py; 4 config.py (SimConfig)";
        }
    }

    requirement def <'OBL-C01-4'> OBL_C01_4 {
        doc /*
         * A configuration shall keep the mapping it loaded, the file as read or a scenario's
         * merged base followed by its scenario section as the file states it, and hand a new copy
         * of it to a run to record.
         */
        @ObligationMeta {
            source = "SYSTEM.md 4 config.py (merged_mapping)";
        }
    }

    requirement def <'OBL-C02-1'> OBL_C02_1 {
        doc /*
         * A key that the file's sections, the domain, fluid, particle, HEPA reference, solver,
         * transport, turbulence, transient or placement block, a boundary segment, an obstacle, a
         * sensor, a mesh axis, the scenario section or an event's change does not accept shall be
         * refused at load, naming the key; the retired solver.pressure_tol is refused naming
         * pressure_rtol.
         */
        @ObligationMeta {
            source = "SYSTEM.md 4 config.py (SimConfig: the solver, transport, turbulence, transient and placement blocks); 4 config.py (BoundarySpec and the segment rules)";
        }
    }

    requirement def <'OBL-C02-2'> OBL_C02_2 {
        doc /*
         * A missing section or key, a section or entry of the wrong shape, a bool or a value that
         * is not a number where a number is expected, a value that is not finite, and a value out
         * of its range shall each be refused at load, naming the key.
         */
        @ObligationMeta {
            source = "SYSTEM.md 4 config.py (SimConfig); 2.3 REQ-C02";
        }
    }

    requirement def <'OBL-C02-3'> OBL_C02_3 {
        doc /*
         * A boundary segment shall be refused at load, naming it, when it carries a key its type
         * does not take, a concentration or hepa_filtered key on an inlet whose normal velocity is
         * zero, a concentration list of the wrong length or with a negative, NaN or infinite
         * value, or a bool where a number or a string is expected; two segments on one edge whose
         * ranges overlap in more than a point are refused naming both, and ranges meeting at one
         * coordinate load.
         */
        @ObligationMeta {
            source = "SYSTEM.md 4 config.py (BoundarySpec, the paragraph on the concentration keys)";
        }
    }

    requirement def <'OBL-C02-4'> OBL_C02_4 {
        doc /*
         * The fixed-flow outlets shall leave the flow balance determined: with no pressure outlet,
         * at least one states no velocity, or the stated outflow equals the inflow on the
         * configured extents to within 1e-9 relative; with a pressure outlet, every one states its
         * velocity. A fixed-flow outlet in a file with no velocity inlet, a velocity on a pressure
         * outlet and a blank velocity on a fixed-flow outlet are refused at load.
         */
        @ObligationMeta {
            source = "SYSTEM.md 4 config.py (the fixed_flow_outlet paragraphs); 3.2 config.py";
        }
    }

    requirement def <'OBL-C02-5'> OBL_C02_5 {
        doc /*
         * A vent shall be refused at load, naming the segment, when its obstacle is unknown or
         * shared by two obstacles, its face is not one of the four, its obstacle, face or velocity
         * is missing, its extent lies outside the face's span, is empty or is on the other axis,
         * its face is on the domain edge or has another obstacle against it, it overlaps another
         * vent on the face, its type is not a velocity inlet or a fixed-flow outlet, it carries
         * velocity components, a vent key sits on a domain-edge segment, or its recirculate_from
         * is not on a velocity inlet, names no fixed-flow vent of the same obstacle, comes with a
         * concentration or names an intake whose flow differs from the discharge's.
         */
        @ObligationMeta {
            source = "SYSTEM.md 4 config.py (the vent paragraph)";
        }
    }

    requirement def <'OBL-C02-6'> OBL_C02_6 {
        doc /*
         * Each mesh axis shall give at most one of a ratio of at least 1, a wall spacing in (0,
         * length / n] or breakpoints; breakpoints from 0 to the axis length, strictly increasing,
         * each spacing positive and below the segments beside it, are refused unless their faces
         * give the axis's cell count and no two neighbouring widths differ by a ratio above
         * MAX_GROWTH_RATIO (1.2).
         */
        @ObligationMeta {
            source = "SYSTEM.md 4 config.py (stretch_x, stretch_y); 3.2 mesh.py";
        }
    }

    requirement def <'OBL-C02-7'> OBL_C02_7 {
        doc /*
         * The solver block's keys shall be checked at load: the relaxation factors in (0, 1],
         * pressure_rtol in PRESSURE_RTOL_BOUNDS and max_pressure_iter required, the preconditioner
         * and the stopping rule one of their lists, and the optional counts positive, each absent
         * key taking its stated default.
         */
        @ObligationMeta {
            source = "SYSTEM.md 4 config.py (SimConfig, the solver block)";
        }
    }

    requirement def <'OBL-C02-8'> OBL_C02_8 {
        doc /*
         * The transport section shall be checked at load: cfl_number in (0, CFL_NUMBER_BOUND], the
         * advection scheme umist or upwind, the implicit solve's cap and tolerance positive,
         * conservation_limit in (0, 1) and leftover_share in (0, 1], and turbulent_schmidt
         * positive and finite or absent, with no default in code.
         */
        @ObligationMeta {
            source = "SYSTEM.md 4 config.py (transport); 3.2 config.py";
        }
    }

    requirement def <'OBL-C02-9'> OBL_C02_9 {
        doc /*
         * The turbulence section shall be checked at load, every key required but variant and
         * advection_scheme; with it present the stopping rule must be error_estimate, and every
         * velocity inlet that admits air states turbulence_intensity in (0, 1) and a positive
         * dissipation_length, which are refused on any other segment, on an inlet with zero normal
         * velocity and with the section absent.
         */
        @ObligationMeta {
            source = "SYSTEM.md 4 config.py (turbulence; the paragraph on the inlet turbulence keys)";
        }
    }

    requirement def <'OBL-C02-10'> OBL_C02_10 {
        doc /*
         * The transient section shall be checked at load: its scheme one of TRANSIENT_SCHEMES, its
         * step tolerance and cap positive, its forces naming an obstacle with a positive reference
         * velocity; it is refused with a scenario section, with the turbulence section, and unless
         * solver.t_end is a whole number of solver.dt to a relative STEP_COUNT_ROUNDING.
         */
        @ObligationMeta {
            source = "SYSTEM.md 4 config.py (transient)";
        }
    }

    requirement def <'OBL-C02-11'> OBL_C02_11 {
        doc /*
         * A scenario's events shall be checked at load against ADR-014 B's rules, and every
         * interval's merged mapping shall load through the same validation as a file; a
         * recirculating pair of the base whose intake draws while no discharge returns it is
         * refused.
         */
        @ObligationMeta {
            source = "SYSTEM.md 4 config.py (scenario, EventSpec and the refusals at load)";
        }
    }

    requirement def <'OBL-C02-12'> OBL_C02_12 {
        doc /*
         * The class limits shall be given by size or by an ISO 14644-1 class number alone, from
         * which each class's limit is 10^N (0.1 um / D)^2.08 rounded to three significant figures;
         * a class number not a finite number from 1 to 9, or beside another key, is refused at
         * load, and a class with no limit of its diameter is refused where the limits are read.
         */
        @ObligationMeta {
            source = "SYSTEM.md 4 config.py (thresholds, iso_class)";
        }
    }

    requirement def <'OBL-C02-13'> OBL_C02_13 {
        doc /*
         * The placement section shall be checked at load: its mount a non-empty list of
         * MOUNT_SURFACES with none twice, the standoff and the count positive, the rule one of
         * PLACEMENT_RULES, the coverage time positive or absent, the stand height, required when a
         * stand is named and checked whenever given, two finite heights, the low one non-negative
         * and below the high one, the high one within the room, and all_clear an int from 0 to the
         * count less one.
         */
        @ObligationMeta {
            source = "SYSTEM.md 4 config.py (placement)";
        }
    }

    requirement def <'OBL-C02-14'> OBL_C02_14 {
        doc /*
         * solver.backend shall be reference, core or cuda, the reference when absent; core and
         * cuda are refused at load with a transient section, and the compiled module and the
         * device are looked for where a core solver or march is built, not at load, so a core
         * run's file is read where the core is not built.
         */
        @ObligationMeta {
            source = "SYSTEM.md 3.2 config.py (solver.backend)";
        }
    }

    requirement def <'OBL-C03-1'> OBL_C03_1 {
        doc /*
         * A scenario file's own sections shall merge over its base's, mappings merging and lists
         * replacing whole, every attribute being the merged base's; the file states solver.t_end,
         * solver.output_interval and transport.cfl_number itself.
         */
        @ObligationMeta {
            source = "SYSTEM.md 4 config.py (scenario); 3.2 config.py";
        }
    }

    requirement def <'OBL-C03-2'> OBL_C03_2 {
        doc /*
         * A scenario's interval boundaries, the events active at a time and an interval's
         * configuration shall each have one derivation, read alike by the loader's check of every
         * interval and by the scenario manager: two event times within EVENT_TIME_RTOL of t_end of
         * each other are one instant, an event is active from its start until its end, and an
         * interval's configuration is the merged base with its active events' replacements and
         * sets applied, an empty replacement removing a segment.
         */
        @ObligationMeta {
            source = "SYSTEM.md 4 config.py (ScenarioSpec); 3.2 config.py";
        }
    }

    requirement def <'OBL-C04-1'> OBL_C04_1 {
        doc /*
         * Each physical constant shall be defined once, in src/constants.py, in SI units with its
         * unit named; no module defines its own copy, and a constant's name and value do not
         * change.
         */
        @ObligationMeta {
            source = "SYSTEM.md 3.2 constants.py; 2.3 REQ-C04";
        }
    }

    requirement def <'OBL-S07-1'> OBL_S07_1 {
        doc /*
         * The layout shall give u the shape [ny, nx + 1], v [ny + 1, nx] and pressure and every
         * scalar [ny, nx], allocate them zeroed, float64 and contiguous, and refuse a u and a v
         * whose shapes do not describe one mesh.
         */
        @ObligationMeta {
            source = "SYSTEM.md 4 staggered.py; 3.2 staggered.py";
        }
    }

    requirement def <'OBL-S07-2'> OBL_S07_2 {
        doc /*
         * The face-to-centre average shall be the plain mean of a cell's two faces, exact on a
         * constant field, reproducing a linear one and second order on any mesh of the module.
         */
        @ObligationMeta {
            source = "SYSTEM.md 4 staggered.py (to_cell_centers); 3.2 staggered.py; 3.2 mesh.py";
        }
    }

    requirement def <'OBL-S11-1'> OBL_S11_1 {
        doc /*
         * Each axis's faces shall start at 0 and end at the room's width or height exactly, each
         * cell centre the midpoint of its two faces, and the face distances the centre-to-centre
         * spacing, with the wall to the first centre at the two boundary faces.
         */
        @ObligationMeta {
            source = "SYSTEM.md 4 mesh.py; 3.2 mesh.py";
        }
    }

    requirement def <'OBL-S11-2'> OBL_S11_2 {
        doc /*
         * A wall-clustered axis given its ratio or its wall spacing shall derive the other,
         * mirrored about the midpoint; an axis with breakpoints shall take the loader's faces as
         * they are, each breakpoint a face, never the uniform path; and an axis at the ratio 1
         * without breakpoints shall be the uniform construction bit for bit.
         */
        @ObligationMeta {
            source = "SYSTEM.md 4 mesh.py; 3.2 mesh.py";
        }
    }

    requirement def <'OBL-S12.1-2'> OBL_S12_1_2 {
        doc /*
         * A segment shall cover a point when it sits on the same edge and the point's coordinate
         * lies within its range, inclusive at both ends; the first covering segment in
         * configuration order wins, a point no segment covers is a no-slip wall, and a point whose
         * cell behind is SOLID is a wall with no segment. The coverage of a run of points refuses
         * coordinates and SOLID flags of different lengths.
         */
        @ObligationMeta {
            source = "SYSTEM.md 4 boundary_registry.py; 3.2 boundary_registry.py";
        }
    }

    requirement def <'OBL-S12.1-3'> OBL_S12_1_3 {
        doc /*
         * A segment's condition shall be its type and its prescribed velocity: an inlet's explicit
         * components, a missing one zero, or else its magnitude decomposed normal to the edge and
         * inward; none for a wall or a pressure outlet; and for a fixed-flow outlet its stated
         * velocity outward and zero tangentially, or zero when it states none, the share being the
         * velocity layer's to resolve.
         */
        @ObligationMeta {
            source = "SYSTEM.md 4 boundary_registry.py (condition_of, fixed_flow_condition); 3.2 boundary_registry.py";
        }
    }

    requirement def <'OBL-S12.1-4'> OBL_S12_1_4 {
        doc /*
         * Every boundary layer shall read the cells behind a domain edge's faces, in face order,
         * and which of them are SOLID from one derivation, and an equipment vent's faces from one
         * derivation on the obstacle's cells, so that no two layers disagree about an edge's or a
         * vent's faces.
         */
        @ObligationMeta {
            source = "SYSTEM.md 4 staggered.py (edge_cells, edge_cell_inputs, obstacle_face_inputs); 3.2 staggered.py";
        }
    }

    requirement def <'OBL-S12.1-5'> OBL_S12_1_5 {
        doc /*
         * On an obstacle face the first covering vent in configuration order shall take a point, a
         * point no vent covers is a wall, and a vent's condition is the one it prescribes on the
         * domain edge its face plays to the room, so the sign of its velocity follows that table.
         */
        @ObligationMeta {
            source = "SYSTEM.md 4 boundary_registry.py (coverage_on, ROOM_EDGE_OF_FACE); 3.2 boundary_registry.py";
        }
    }

    requirement def <'OBL-S12.1-6'> OBL_S12_1_6 {
        doc /*
         * The cells an obstacle makes SOLID shall come from one rule, a cell's centre within the
         * obstacle's bounds to within OBSTACLE_EDGE_TOLERANCE of the cell's width on each edge,
         * read both by the cell classification and by the vents' faces, so that a change to the
         * rule moves both together.
         */
        @ObligationMeta {
            source = "SYSTEM.md 4 mesh.py (cell_type, obstacle_mask); 3.2 mesh.py";
        }
    }

    requirement def <'OBL-S13-1'> OBL_S13_1 {
        doc /*
         * The face velocities shall be read-only, contiguous float64 copies that own their data,
         * the constructor refusing anything else, a read-only view of a writeable array included,
         * and compared and hashed by identity.
         */
        @ObligationMeta {
            source = "SYSTEM.md 4 staggered.py (FaceVelocities); 3.2 staggered.py";
        }
    }

    /* --- The flow solve's obligations (prompt 117) --- */

    requirement def <'OBL-S12-1'> OBL_S12_1 {
        doc /*
          * The velocity boundary shall write the normal components on the domain-edge faces only,
          * exactly where the condition is Dirichlet (a wall zero, an inlet its prescribed velocity,
          * a fixed-flow outlet its resolved outward velocity), leave the pressure-outlet faces and
          * every other entry untouched, write nothing outside the domain and nothing to the
          * pressure, and refuse arrays that are not a staggered pair; a SOLID cell on an edge is a
          * wall on every query.
         */
        @ObligationMeta {
            source = "SYSTEM.md 4 boundary_staggered.py (apply_normal_velocity); 3.2 boundary_staggered.py";
        }
    }

    requirement def <'OBL-S12-2'> OBL_S12_2 {
        doc /*
          * The tangential data shall be per edge the component, a Dirichlet mask and a value of
          * shape [n + 1] and the wall distance the mesh holds at that edge, the pressure-outlet
          * data a mask of shape [n] at the gauge datum, every array read-only; a fixed-flow
          * outlet's tangential locations are Dirichlet zero and it is no pressure outlet.
         */
        @ObligationMeta {
            source = "SYSTEM.md 4 boundary_staggered.py (tangential_conditions, pressure_outlets); 3.2 boundary_staggered.py";
        }
    }

    requirement def <'OBL-S12-3'> OBL_S12_3 {
        doc /*
          * The inlet flux shall sum the inward normal velocity times the face width over the faces
          * the shared coverage gives each segment, so a face counts for one segment at most, and
          * count velocity inlets and discharge vents only; the largest boundary velocity counts
          * inlets, moving walls and discharges, never an outlet.
         */
        @ObligationMeta {
            source = "SYSTEM.md 4 boundary_staggered.py (get_inlet_flux, get_total_inlet_flux, get_max_boundary_velocity); 3.2 boundary_staggered.py";
        }
    }

    requirement def <'OBL-S12-4'> OBL_S12_4 {
        doc /*
          * Every vent face shall carry its normal velocity, with the sign its face gives, written
          * by the same imposition; a vent that covers no face of the mesh, a closed box whose
          * stated outflow differs from its inflow on the faces, and a recirculating pair whose
          * flows differ there, each by more than MESH_BALANCE_TOLERANCE (1e-12), are refused when
          * the boundary is built; a configuration without vents is bitwise unchanged.
         */
        @ObligationMeta {
            source = "SYSTEM.md 4 boundary_staggered.py (the vents, ADR-014 J); 3.2 boundary_staggered.py";
        }
    }

    requirement def <'OBL-S12-5'> OBL_S12_5 {
        doc /*
          * The momentum predictor shall keep a vent face at the value the imposition wrote, as no
          * unknown (a zero diagonal), predict every other face of a SOLID cell as zero, and read
          * the boundary entries of u and v as given and never write them; the pressure correction
          * puts no coefficient across a vent face and takes its flux into the right-hand side as
          * stored.
         */
        @ObligationMeta {
            source = "SYSTEM.md 4 momentum.py (the vents, step 0b); 3.2 momentum.py";
        }
    }

    requirement def <'OBL-S18-1'> OBL_S18_1 {
        doc /*
          * A fixed-flow outlet shall be Dirichlet in both components, its outward velocity the
          * stated one or the equal share of the discrete inflow less the stated outflow over the
          * faces the shared coverage gives the segments that state none, so the outflow equals the
          * inflow to rounding on any mesh, and zero tangentially; it is neither a pressure outlet
          * nor inflow and does not enter the largest boundary velocity; a domain whose only outlets
          * are fixed-flow has no pressure outlet, which engages the corrector's pin; the boundary
          * is refused when those segments cover no face or the remainder is not positive.
         */
        @ObligationMeta {
            source = "SYSTEM.md 4 boundary_staggered.py (fixed_flow_velocities, has_pressure_outlet); 3.2 boundary_staggered.py";
        }
    }

    requirement def <'OBL-S12.1-7'> OBL_S12_1_7 {
        doc /*
          * A vent's faces shall be derived once, from the layout's obstacle faces and the
          * registry's coverage of them, into runs whose fields, order and read-only arrays the
          * velocity, turbulence and concentration layers all read, with masks of the normal and
          * tangential vent faces in their fixed shapes; a configuration without vents gets no runs
          * and all-false masks.
         */
        @ObligationMeta {
            source = "SYSTEM.md 4 boundary_vents.py (vent_runs, vent_face_masks); 3.2 boundary_vents.py";
        }
    }

    requirement def <'OBL-S09-1'> OBL_S09_1 {
        doc /*
          * The prediction shall return u* [ny, nx + 1] and v* [ny + 1, nx] with the boundary
          * entries as given and the faces of SOLID cells zero, and the un-relaxed diagonals a_p_u
          * and a_p_v, positive exactly at the unknown faces and zero elsewhere, so a_p > 0 is the
          * mask of correctable faces.
         */
        @ObligationMeta {
            source = "SYSTEM.md 4 momentum.py (predict); 3.2 momentum.py";
        }
    }

    requirement def <'OBL-S09-2'> OBL_S09_2 {
        doc /*
          * The QUICK face value shall be the quadratic through the two nodes the face separates and
          * the next node upstream, its weights from the node positions, in Leonard's boundary form
          * at the ends; its signature, the low-side node index, the flow mask, the far node and the
          * caller's boundary value at its physical location are what the transport face value
          * reads.
         */
        @ObligationMeta {
            source = "SYSTEM.md 4 momentum.py (quick_face_values); 3.2 momentum.py";
        }
    }

    requirement def <'OBL-S09-3'> OBL_S09_3 {
        doc /*
          * Each prediction shall take the configured number of under-relaxed Jacobi sweeps, one by
          * default, the diagonal divided by alpha_velocity and (1 - alpha) / alpha a_P phi held at
          * the outer iterate over the sweeps.
         */
        @ObligationMeta {
            source = "SYSTEM.md 4 momentum.py (first paragraph); 3.2 momentum.py";
        }
    }

    requirement def <'OBL-S14-1'> OBL_S14_1 {
        doc /*
          * With no effective viscosity and no wall viscosity the prediction shall be the scalar
          * path's bitwise, and a uniform field equal to air's the same bytes; a given field takes
          * the harmonic-then-width-weighted face rule and form b's stress source, a SOLID cell its
          * neighbour's value; a malformed field is refused before any arithmetic; the stencil
          * viscosity, handed back as the wall viscosity, changes no bit.
         */
        @ObligationMeta {
            source = "SYSTEM.md 4 momentum.py (predict: mu_eff, wall_mu; stencil_viscosity); 3.2 momentum.py";
        }
    }

    requirement def <'OBL-S17-1'> OBL_S17_1 {
        doc /*
          * A tangential unknown beside an obstacle face shall take the domain edge's wall stencil,
          * the wall half a cell away at zero velocity, with Leonard's boundary form in the QUICK
          * correction, and a face bounding SOLID on one side only is a wall over its whole span;
          * the stencil changes coefficients only beside SOLID cells.
         */
        @ObligationMeta {
            source = "SYSTEM.md 4 momentum.py (obstacle faces); 3.2 momentum.py";
        }
    }

    requirement def <'OBL-N04-1'> OBL_N04_1 {
        doc /*
          * Without a time derivative the prediction shall be the steady path's bitwise; with one,
          * every unknown face's diagonal gains w_0 rho V / dt and its source the earlier levels'
          * terms, with the implicit Euler weights (1, -1) or BDF2's (3/2, -2, 1/2), dt a finite
          * positive float and each level of its component's shape and finite, so the corrector's d
          * carries the time derivative.
         */
        @ObligationMeta {
            source = "SYSTEM.md 4 momentum.py (predict: transient); 3.2 momentum.py";
        }
    }

    requirement def <'OBL-S04-1'> OBL_S04_1 {
        doc /*
          * The correction's right-hand side shall be the discrete divergence of the stored face
          * velocities, with no interpolation and no compatibility correction, so its residual b + A
          * p' is the corrected faces' mass imbalance cell by cell to the face arithmetic's
          * rounding; the imbalance is zero in a SOLID cell.
         */
        @ObligationMeta {
            source = "SYSTEM.md 4 pressure.py (PressureCorrector, mass_imbalance); 3.2 pressure.py";
        }
    }

    requirement def <'OBL-S08-1'> OBL_S08_1 {
        doc /*
          * The solve shall be preconditioned conjugate gradients from zero, stopping when the
          * residual norm is at most the larger of pressure_rtol times the right-hand side's and
          * RESIDUAL_FLOOR times the flux scale, confirmed on the true residual formed once more,
          * restarting from it when the confirmation fails, and capped at max_pressure_iter with the
          * cap reported; a zero right-hand side returns at once; malformed tolerances, floors and
          * caps are refused.
         */
        @ObligationMeta {
            source = "SYSTEM.md 4 pressure.py (conjugate_gradient, correct); 3.2 pressure.py";
        }
    }

    requirement def <'OBL-S08-2'> OBL_S08_2 {
        doc /*
          * A closed domain's right-hand side shall be projected onto the range before the solve and
          * p' pinned at the first FLUID cell after it; an outlet face is corrected against p' = 0
          * with the nearest interior diagonal; a closed domain whose cells with an equation are not
          * one component, and an open one with a component no outlet reaches, are refused.
         */
        @ObligationMeta {
            source = "SYSTEM.md 4 pressure.py (PressureCorrector); 3.2 pressure.py";
        }
    }

    requirement def <'OBL-S08-3'> OBL_S08_3 {
        doc /*
          * A change to the solve that moves saved fields beyond rounding shall raise
          * PRESSURE_SOLVER_VERSION, whose label in STAGGERED_METHODS names the method the harness
          * and the scripts carry; a version with no label of its own fails at import.
         */
        @ObligationMeta {
            source = "SYSTEM.md 4 pressure.py (PRESSURE_SOLVER_VERSION, STAGGERED_METHODS); 3.2 pressure.py";
        }
    }

    requirement def <'OBL-S08-4'> OBL_S08_4 {
        doc /*
          * The coarse operators shall be the exact Galerkin product of piecewise-constant 2x2
          * aggregation, so a closed domain's constant null space and the SOLID rows reach every
          * level, and the cycle symmetric, positive on the range and zero at cells with no
          * equation, leaving its argument unchanged; a system that is not weakly diagonally
          * dominant is refused.
         */
        @ObligationMeta {
            source = "SYSTEM.md 4 multigrid.py; 3.2 multigrid.py";
        }
    }

    requirement def <'OBL-S08-5'> OBL_S08_5 {
        doc /*
          * Under the jacobi key no multigrid shall run and the correction is the base loop's
          * bitwise; with the key absent the correction is the multigrid one's bitwise.
         */
        @ObligationMeta {
            source = "SYSTEM.md 4 multigrid.py; 3.2 multigrid.py";
        }
    }

    requirement def <'OBL-S05-1'> OBL_S05_1 {
        doc /*
          * A steady solve shall return cell-centred [ny, nx] float64 contiguous fields, call the
          * iteration callback once per outer iteration with cell-centred fields and the corrector's
          * counts, reset its counts, cap hits and stage timers at the start of each solve, and
          * scale its residual by the reference velocity F_ref / (rho h).
         */
        @ObligationMeta {
            source = "SYSTEM.md 4 solver_staggered.py (StaggeredSolver); 3.2 solver_staggered.py";
        }
    }

    requirement def <'OBL-S01-1'> OBL_S01_1 {
        doc /*
          * Under velocity_step the solve shall stop when the residual is below convergence_tol,
          * never on an outer iteration whose correction reached its cap, and keep that residual's
          * definition under both rules; every solve sets converged and its stop reason and resets
          * them at its start, a solve at the cap reported as not converged.
         */
        @ObligationMeta {
            source = "SYSTEM.md 4 solver_staggered.py (the stop); 3.2 solver_staggered.py";
        }
    }

    requirement def <'OBL-S13-2'> OBL_S13_2 {
        doc /*
          * The face velocities shall be none before the first solve and set at the end of every
          * solve, converged or not, their two-face averages the returned cell means and their mass
          * imbalance the last mass imbalance, bitwise.
         */
        @ObligationMeta {
            source = "SYSTEM.md 4 solver_staggered.py (face_velocities); 3.2 solver_staggered.py";
        }
    }

    requirement def <'OBL-S05-2'> OBL_S05_2 {
        doc /*
          * Beside the faces every solve shall set its flow state and steady checkpoint, none for
          * one whose fields are not finite; a start from rest is the old solve bitwise, a warm
          * start rebuilds the eddy viscosity from k and eps and restarts the rule, and a resume
          * continues the checkpoint's solve bitwise, refused for a converged checkpoint, another
          * rule version, another grid or a warm start beside it.
         */
        @ObligationMeta {
            source = "SYSTEM.md 4 solver_staggered.py (initial, resume, flow_state, steady_checkpoint); 3.2 solver_staggered.py";
        }
    }

    requirement def <'OBL-S16-2'> OBL_S16_2 {
        doc /*
          * A solve given no eddy viscosity, or a field of zeros, shall be the laminar solve
          * bitwise; a malformed field is refused before the first iteration, and one beside the
          * turbulence section, whose model is the solve's one source of it.
         */
        @ObligationMeta {
            source = "SYSTEM.md 4 solver_staggered.py (solve_steady: eddy_viscosity); 3.2 solver_staggered.py";
        }
    }

    requirement def <'OBL-N04-2'> OBL_N04_2 {
        doc /*
          * A time-accurate march shall step to t_end by dt, each step outer iterations until the
          * largest cell-centred velocity change is below step_tol times the largest boundary
          * velocity and not on a capped correction, its first step implicit Euler and later ones
          * BDF2; a step at its cap or with a non-finite residual raises with every record so far;
          * it is laminar only, and a resume continues it bitwise.
         */
        @ObligationMeta {
            source = "SYSTEM.md 4 solver_staggered.py (solve_transient); 3.2 solver_staggered.py";
        }
    }

    requirement def <'OBL-S01-2'> OBL_S01_2 {
        doc /*
          * The error_estimate rule shall answer converged only when the estimate, the worst cell
          * imbalance, the absolute imbalance over the flux scale and the signed domain sum are all
          * below their tolerances, and with condition (e) the eddy viscosity's estimate; it
          * evaluates the imbalance only once the estimates are met, and gives no estimate while its
          * window is short, a step in it is zero or not finite, or the fitted rate is outside (0,
          * 1).
         */
        @ObligationMeta {
            source = "SYSTEM.md 4 stopping.py (ErrorEstimateRule.update); 3.2 stopping.py";
        }
    }

    requirement def <'OBL-S01-3'> OBL_S01_3 {
        doc /*
          * The rule's version shall be 3 without condition (e) and 5 with it, read through the
          * solver, and its window, the rate fits' steps oldest first, shall restore a new rule so
          * that its estimates and stops are its source's; a window that cannot have come from a
          * rule is refused. The iteration snapshot keeps its fields in their positions.
         */
        @ObligationMeta {
            source = "SYSTEM.md 4 stopping.py (version, window, restore, IterationState); 3.2 stopping.py";
        }
    }

    requirement def <'OBL-S15-2'> OBL_S15_2 {
        doc /*
          * A step of k and eps shall raise a positivity error naming the least value unless k and
          * eps are positive and finite at every non-SOLID cell after it, clipping nothing; every
          * check of the state, the faces and the conditions comes before any arithmetic; the
          * coupled solve stops there naming the outer iteration.
         */
        @ObligationMeta {
            source = "SYSTEM.md 4 turbulence.py (step); 3.2 turbulence.py";
        }
    }

    requirement def <'OBL-S14-2'> OBL_S14_2 {
        doc /*
          * The turbulence state shall hold k, eps and the kinematic eddy viscosity, [ny, nx],
          * read-only and zero in SOLID cells, and the conditions the caller builds every step their
          * fields, shapes and dtypes; a step takes either the per-cell pseudo-time step, refused on
          * a field at rest, or one true-time step, refused above the stable step.
         */
        @ObligationMeta {
            source = "SYSTEM.md 4 turbulence.py (TurbulenceState, TurbulenceConditions, step); 3.2 turbulence.py";
        }
    }

    requirement def <'OBL-S14-3'> OBL_S14_3 {
        doc /*
          * The variants' constants shall be the sourced values, standard (0.09, 1.44, 1.92, 1.0,
          * 1.3) and RNG (0.0845, 1.42, 1.68, 0.7194, 0.7194, eta_0 4.38, beta 0.012), module
          * constants and not configuration.
         */
        @ObligationMeta {
            source = "SYSTEM.md 4 turbulence.py (VARIANTS); 3.2 turbulence.py";
        }
    }

    requirement def <'OBL-S17-2'> OBL_S17_2 {
        doc /*
          * The wall functions shall give mu_w on the wall faces in the wall viscosity's layout and
          * the caller's values elsewhere, hold each wall cell's eps and give its production
          * together, from the floor Y_STAR_FLOOR computed from KAPPA and E_WALL, set the inlets' k
          * and eps from the intensity and length, and start the solve from the inflow-weighted
          * means, refusing a room where no velocity inlet admits air.
         */
        @ObligationMeta {
            source = "SYSTEM.md 4 turbulence.py (TurbulenceBoundary, wall_viscosity, inflow_values); 3.2 turbulence.py";
        }
    }

    requirement def <'OBL-S14-4'> OBL_S14_4 {
        doc /*
          * With the turbulence section each outer iteration shall predict with mu + rho nu_t and
          * the wall functions' wall viscosity, correct, step k and eps on the corrected faces in
          * pseudo-time and relax nu_t by alpha_turbulence, from the inlets' k and eps, and hand the
          * stopping rule the eddy viscosity's step and scale.
         */
        @ObligationMeta {
            source = "SYSTEM.md 4 solver_staggered.py (the coupled solve); 3.2 turbulence.py";
        }
    }

    requirement def <'OBL-N04-3'> OBL_N04_3 {
        doc /*
          * The gauge shall read the pressure of the live cell beside each face and the shear by the
          * momentum predictor's obstacle wall stencil, give drag +x downstream and lift +y up and
          * the coefficients over 0.5 rho U^2 D with D the obstacle's height, and read the Strouhal
          * number from at least ten periods of the lift, refusing fewer.
         */
        @ObligationMeta {
            source = "SYSTEM.md 4 forces.py; 3.2 forces.py";
        }
    }

    /* --- Operating the room's obligations (prompt 118) --- */

    requirement def <'OBL-T16-1'> OBL_T16_1 {
        doc /*
          * The scenario manager shall divide the run into intervals [t_start, t_end) that cover it
          * from 0 to t_end without gaps and whose boundaries are every event's start and end, so
          * that an event is active from its start and has expired at its end and none starts or
          * ends inside an interval; each interval's configuration shall be the merged base with its
          * active replacements and sets applied, and every call shall return new objects.
         */
        @ObligationMeta {
            source = "SYSTEM.md 4 scenarios.py (intervals; Interval); 3.2 scenarios.py";
        }
    }

    requirement def <'OBL-T16-2'> OBL_T16_2 {
        doc /*
          * An interval's flow state shall be keyed by the SHA-256 of the segment keys the velocity
          * layer reads (FLOW_KEYS), over the segments in configuration order with contiguous pieces
          * of one segment joined, and every segment key shall be in exactly one of FLOW_KEYS and
          * TRANSPORT_KEYS, so that an event that changes transport keys alone adds no flow state
          * and a new key is classified before it loads; a state joined from pieces is the split
          * state to the rounding of the inflow summed per segment, not bitwise; and the number of
          * distinct states, the run's flow cost in solves, shall be reported when the manager is
          * built, before anything is solved.
         */
        @ObligationMeta {
            source = "SYSTEM.md 4 scenarios.py (flow_states; n_flow_states; FLOW_KEYS, TRANSPORT_KEYS; flow_segments; flow_fingerprint); 3.2 scenarios.py";
        }
    }

    requirement def <'OBL-T16-3'> OBL_T16_3 {
        doc /*
          * An interval's concentration boundary shall be built from the interval's own
          * configuration, and the initial fields shall be the initial event's value per class on
          * the non-SOLID cells, zero in SOLID cells, and zero without an initial event.
         */
        @ObligationMeta {
            source = "SYSTEM.md 4 scenarios.py (conditions_for; initial_fields)";
        }
    }

    requirement def <'OBL-T16-4'> OBL_T16_4 {
        doc /*
          * The scenario manager shall be refused, when it is built and before a run starts, for a
          * configuration without a scenario, on a mesh of another grid, and for an interval's vent
          * that the vents' one derivation refuses on the mesh.
         */
        @ObligationMeta {
            source = "SYSTEM.md 4 scenarios.py (ScenarioManager)";
        }
    }

    requirement def <'OBL-T17-1'> OBL_T17_1 {
        doc /*
          * The sources at a time shall be one [ny, nx] rate per class, summed over the active
          * sources: a source's rate uniform over the non-SOLID cells whose centres lie in its box,
          * an emission divided by those cells' area, and zero in SOLID cells and elsewhere; every
          * class shall have its array when no source is active, and a box with no non-SOLID cell
          * centre shall be refused when the manager is built.
         */
        @ObligationMeta {
            source = "SYSTEM.md 4 scenarios.py (sources_at; ScenarioManager); 3.2 scenarios.py";
        }
    }

    requirement def <'OBL-A05-1'> OBL_A05_1 {
        doc /*
          * Placement shall read a run's arrival maps from its /arrival/ group, resolved to the
          * step, or, where the group is absent or refused, rebuild them from its stored frames with
          * the thresholds, mesh and contaminating events of the configuration the file records, on
          * the channels and by the march's rule, flagged frame-resolved with the reason; a rebuilt
          * map is never before the step map, reaches no cell it does not, and misses a cell at or
          * above its threshold only between two frames.
         */
        @ObligationMeta {
            source = "SYSTEM.md 4 placement.py (arrival_from_frames; arrival_from_run; RunArrival); 3.2 placement.py";
        }
    }

    requirement def <'OBL-A05-2'> OBL_A05_2 {
        doc /*
          * A layout shall be scored over units of (scenario, contaminating event, counter channel),
          * every contaminating event of every scenario in every channel, channel k the sum of class
          * k and every larger class (class k alone for an older file's per-class maps); a unit's
          * latency at a cell is its arrival less its event's onset, and its cap its run's t_final
          * less the onset.
         */
        @ObligationMeta {
            source = "SYSTEM.md 4 placement.py (latency; detection_units; Units; exclude_units); 3.2 placement.py";
        }
    }

    requirement def <'OBL-A05-3'> OBL_A05_3 {
        doc /*
          * A layout's score shall be, per unit, the least latency over its cells, read as the worst
          * case (the largest, infinite when a unit is undetected), the mean of the latencies capped
          * at each unit's cap and the coverage within a stated time, and flagged when a unit is
          * frame-resolved; the search shall remove and report the units no candidate reaches, be
          * exact for one and two sensors under either rule and for the worst case at any count by a
          * set cover, fall to the mean rule and say so when no layout of the count detects every
          * coverable unit, break ties under the worst case by the mean and under the mean by the
          * worst case, then by candidate order, and return its cells in row-major order.
         */
        @ObligationMeta {
            source = "SYSTEM.md 4 placement.py (score; given_layout; search; Layout); 3.2 placement.py";
        }
    }

    requirement def <'OBL-A05-4'> OBL_A05_4 {
        doc /*
          * Layouts shall be ranked by the worst case, then the mean, stably, and over one set of
          * units alone: a layout given beside a search is scored over the search's units less those
          * it reports uncovered, and layouts over two unit sets are refused.
         */
        @ObligationMeta {
            source = "SYSTEM.md 4 placement.py (rank; exclude_units); 3.2 placement.py";
        }
    }

    requirement def <'OBL-A05-5'> OBL_A05_5 {
        doc /*
          * The candidates shall be the cells that are not SOLID and whose centre lies within the
          * standoff (Euclidean) of a named surface's faces to the room, or for a stand within the
          * configured height band above the floor with no SOLID cell below, or every such cell for
          * the free set; never a cell with a face on an opening (a non-wall segment or vent) of any
          * configuration or any interval of its scenario, or within the standoff of one, nor a cell
          * inside or within the standoff of a source box, under every scored scenario's
          * configuration; configurations of another room are refused.
         */
        @ObligationMeta {
            source = "SYSTEM.md 4 placement.py (candidates); 3.2 placement.py";
        }
    }

    requirement def <'OBL-A05-6'> OBL_A05_6 {
        doc /*
          * A latency whose arrival falls strictly after a switch of the scenario's flow state at or
          * after the event's onset shall be marked: a switch is an interval boundary at which an
          * event active before it has ended and the flow fingerprint differs from the interval's
          * before, and an end at or after t_end is none.
         */
        @ObligationMeta {
            source = "SYSTEM.md 4 placement.py (flow_switches; after_flow_switch); 3.2 placement.py";
        }
    }

    requirement def <'OBL-A03-3'> OBL_A03_3 {
        doc /*
          * Placement shall never compare two countings: the units, the ranking and the search in
          * two roles shall refuse maps, layouts and unit sets of a cumulative and a per-class
          * counting together, and every record that carries a counting shall take it without a
          * default.
         */
        @ObligationMeta {
            source = "SYSTEM.md 4 placement.py (detection_units; rank; search_roles; RunArrival, Units, ClearUnits, Layout); 3.2 placement.py";
        }
    }

    requirement def <'OBL-A07-1'> OBL_A07_1 {
        doc /*
          * A cell's clear time shall be the earliest stored frame time at or after the end of the
          * scenario's last event (an initial's its start) from which every stored frame reads its
          * channel below the threshold, that end itself where none reads at or above, not clear
          * where the last frame does, and not a number in SOLID cells; the all-clear units are one
          * per scenario and channel of each run whose scenario ends before t_end, read from its
          * frames on the channels, each with the largest spacing of its frames from that end on.
         */
        @ObligationMeta {
            source = "SYSTEM.md 4 placement.py (scenario_end; clear_times; clear_units; ClearUnits); 3.2 placement.py";
        }
    }

    requirement def <'OBL-A07-2'> OBL_A07_2 {
        doc /*
          * A layout's all-clear reading shall give per unit the layout's clear time (the latest of
          * its cells'), the room's (the latest over the live cells, its cell named, the first in
          * row-major order), the premature interval between them (not a number where either is not
          * clear) and the live area's fraction at or above at the layout's clear time; a not clear
          * never enters arithmetic, and the ranking keys are the interval, infinite where the room
          * is not clear and the layout is, and zero where the layout is not clear.
         */
        @ObligationMeta {
            source = "SYSTEM.md 4 placement.py (clear_score; room_clear); 3.2 placement.py";
        }
    }

    requirement def <'OBL-A07-3'> OBL_A07_3 {
        doc /*
          * All-clear sensors shall be added to a detection layout one at a time, each the least
          * worst key, ties by the mean key, then by the least worst fraction, then by candidate
          * order, never a cell already in the layout; the search in two roles searches the
          * detection sensors at the count less the all-clear ones, then adds those.
         */
        @ObligationMeta {
            source = "SYSTEM.md 4 placement.py (add_all_clear; search_roles); 3.2 placement.py";
        }
    }

    requirement def <'OBL-S06-1'> OBL_S06_1 {
        doc /*
          * A cuda run shall take the device's exclusive lock, the operating system's lock on one
          * file under the user's home or the file CFD_DEVICE_LOCK names, before it opens the
          * device, waiting while another process holds it and saying so; the lock shall end with
          * the last process holding the file open, however it ends; a child handed its parent's
          * lock shall hold it through the inherited file and take no other, and a handed descriptor
          * that is not open, is not the lock's file by device and inode, or is that file where
          * another process holds the lock shall be refused.
         */
        @ObligationMeta {
            source = "SYSTEM.md 3.2 device_lock.py";
        }
    }

    /* --- The compiled core's and the scripts' obligations (prompt 119) --- */

    requirement def <'OBL-N03-1'> OBL_N03_1 {
        doc /*
          * The compiled core's binding shall take and return field arrays as float64 [ny, nx],
          * row-major and contiguous, in the shapes core_backend hands in, and compute in double
          * precision on the CPU, refusing an array of another dtype, shape or layout, and an output
          * that overlaps an input, with the reference's exception types.
         */
        @ObligationMeta {
            source = "SYSTEM.md 3.2 core/ (what to check: the nanobind module's arrays); 3.3 Array conventions";
        }
    }

    requirement def <'OBL-N03-2'> OBL_N03_2 {
        doc /*
          * Each block of the compiled core, given the reference's inputs, shall give the
          * reference's output bit for bit where the core copies its order of operations (ADR-017 G)
          * and within 1e-12 of the output's largest magnitude otherwise; an iterative block shall
          * stop at the reference's iteration count, with the count of stop tests that differ
          * reported apart; a chain of blocks is judged block by block. A change of the arithmetic
          * of a reference module the core copies (the momentum predictor, the pressure correction
          * and its conjugate gradients and multigrid, the k-epsilon model and its walls, the
          * stopping rule, the outer iteration, the class step and the march's observation) is one
          * the core follows, which its parity tests fail until it does.
         */
        @ObligationMeta {
            source = "SYSTEM.md 3.2 core/ (what to check: the reference's order where ADR-017 G copies it; REQ-N03's two levels; a change of the arithmetic of each copied module); 3.2 momentum.py, pressure.py, multigrid.py, turbulence.py (core/ with its parity module)";
        }
    }

    requirement def <'OBL-N03-3'> OBL_N03_3 {
        doc /*
          * What the core reads and returns by name shall be the reference's names, so that a
          * renamed field fails at the call and not at the build: a budget's ten terms and a
          * breach's four attributes, which core_backend maps to MassBudget and
          * ConservationBreachError; the fields set_interval reads from a class's ConcentrationFaces
          * and Recirculation and the u and v of a drift's FaceVelocities; the recovery state's six
          * names and the arrival maps' shape, which core_backend hands between the trackers and the
          * core; PressureBreakdown's two attributes and PositivityFailure's six; and the attributes
          * the turbulence model reads from a state, faces and conditions.
         */
        @ObligationMeta {
            source = "SYSTEM.md 3.2 core/ (what to check: the budget's ten terms, the breach's four attributes, set_interval's fields, the march's recovery state and maps, the pressure correction's and the turbulence model's names); 3.2 staggered.py and boundary_concentration.py (the compiled core's binding)";
        }
    }

    requirement def <'OBL-N03-4'> OBL_N03_4 {
        doc /*
          * The orders the core holds shall be the reference's: the edges' order (bottom, top, left,
          * right) of the tangential conditions, the walls and the four edges' entries
          * (is_dirichlet, value, wall_distance); the outlets' edges (left, right, bottom, top); the
          * five coefficient arrays and the multigrid's keys; a variant's seven constants; the faces
          * that admit air, in the order initial_values sums them; and the stopping rule's tuple
          * (window, velocity_scale, flux_scale, iteration_error_tol, mass_imbalance_tol), with
          * RATE_WINDOW handed in, since the core does not hold it.
         */
        @ObligationMeta {
            source = "SYSTEM.md 3.2 core/ (what to check: the momentum predictor's, the pressure correction's, the turbulence model's and the outer iteration's orders)";
        }
    }

    requirement def <'OBL-N03-5'> OBL_N03_5 {
        doc /*
          * Where the reference forms a logarithm or a power, the core shall call the C library on
          * one value at a time, and its parity with the reference shall be read with NumPy's
          * AVX-512 loops off (NPY_DISABLE_CPU_FEATURES=X86_V4), as CI's core job runs it; the
          * device's log, exp and pow shall be this machine's C library's bit for bit.
         */
        @ObligationMeta {
            source = "SYSTEM.md 3.2 core/ (what to check: NumPy's float64 log and power loops; step 5a's elementary; the device's elementary functions, prompt 104)";
        }
    }

    requirement def <'OBL-N03-6'> OBL_N03_6 {
        doc /*
          * Every stage of a cuda run on the device (the class step, the march, the momentum
          * predictor, the pressure correction, the turbulence model and its walls, and the outer
          * iteration) shall be the CPU core's bit for bit, each element the CPU core's expression
          * shared or transcribed, so a change of the CPU core's arithmetic is one the device's
          * transcription follows; a CUDA error shall be a status carrying the runtime's number,
          * raised as _cfdcore.DeviceError, and the device's tests shall skip where no device is
          * found and fail instead under CFD_REQUIRE_CUDA=1.
         */
        @ObligationMeta {
            source = "SYSTEM.md 3.2 core/ (from step 7's first pass, prompt 98, to Phase 6's gate, prompt 108: the device's stages, bit for bit the CPU core's)";
        }
    }

    requirement def <'OBL-N03-7'> OBL_N03_7 {
        doc /*
          * A whole run on the compiled core shall agree with the reference's on the benchmark
          * scenarios within the noise band of ADR-017 H: every decision output and every field
          * within the band's limits, read in its three tiers, and the comparison shall refuse a
          * band whose spread exceeds its limit.
         */
        @ObligationMeta {
            source = "SYSTEM.md 2.6 REQ-N03 (level 2, by scripts/compare_runs.py); 3.2 core/ (what to check: REQ-N03's two levels)";
        }
    }

    requirement def <'OBL-S06-2'> OBL_S06_2 {
        doc /*
          * core_backend shall import _cfdcore only inside the functions that call it, so that it
          * loads where the core is not built, and refuse a compiled run (require_core) where the
          * module cannot be imported and, under cuda, where it was built without CFD_CORE_CUDA or
          * finds no device; the binding shall import nothing from src.
         */
        @ObligationMeta {
            source = "SYSTEM.md 3.2 core_backend.py (_cfdcore imported inside the functions, require_core); 3.2 core/ (the binding imports nothing from src)";
        }
    }

    requirement def <'OBL-S06-3'> OBL_S06_3 {
        doc /*
          * Under a compiled backend the run shall be the reference's with its march and its steady
          * solves in the core: CoreRun is CoreMarch mixed into the march's _Run, replacing march
          * alone, so a change of _Run.march's signature or of the calls run makes around it is one
          * CoreMarch follows; CoreSolver subclasses StaggeredSolver, replaces solve_steady and
          * refuses solve_transient; steady_solver builds a CoreSolver under core and cuda and the
          * class the caller names otherwise; and the core's run makes the reference's decisions,
          * restarts bit for bit and refuses a run file of the other backend.
         */
        @ObligationMeta {
            source = "SYSTEM.md 3.2 core_backend.py; 3.2 core/ (what to check: time_integration.CoreRun is core_backend.CoreMarch mixed into _Run); 3.2 time_integration.py";
        }
    }

    requirement def <'OBL-S06-4'> OBL_S06_4 {
        doc /*
          * The core's march shall read the step count, the times and the plan's counts as dt is
          * read, refusing a bool, a float where a count is read, a time that is not finite and a
          * negative step count (a NaN arrival time, the maps' state before their first update, is
          * not refused); a march stopped by a breach or a refused step shall leave the run
          * finished, so that only restore makes it one at a step boundary again; and core_backend
          * shall refuse a stop reason the core's state does not bear out.
         */
        @ObligationMeta {
            source = "SYSTEM.md 3.2 core/ (what to check: from round 1 of step 3b, March2's reading, a march stopped by a breach, the stop reason)";
        }
    }

    requirement def <'OBL-S06-5'> OBL_S06_5 {
        doc /*
          * A cuda run shall be the core run but for its backend and its stages: its run file
          * records the device's stages (DEVICE_STAGES, ("march", "flow")), its march and flow solve
          * are the device's, the flow state it solves copied to the march on the device, a march
          * call's rows written on a thread of their own while the device runs the next call, the
          * reads a frame or checkpoint needs made before that call, and a _cfdcore.DeviceError
          * carries the place the run stood.
         */
        @ObligationMeta {
            source = "SYSTEM.md 3.2 core_backend.py (DEVICE_STAGES, core_march, flow_modules, flow_solver, device_flow, _Writer, mark_place)";
        }
    }

    requirement def <'OBL-S06-6'> OBL_S06_6 {
        doc /*
          * A cuda run's runner shall resume its child from the run file's last checkpoint after the
          * device's error 719, at most twice, the resumed run the uninterrupted run but for its
          * resume record, and resume no other error.
         */
        @ObligationMeta {
            source = "SYSTEM.md 3.2 core_backend.py (scripts/run_scenario.py, prompt 107: DEVICE_LOST_ERROR, PLACE_ATTR, device_error_number, inject_device_fault)";
        }
    }

    requirement def <'OBL-S06-7'> OBL_S06_7 {
        doc /*
          * The runner's child shall run in a session of its own: an interrupt reaches the runner
          * alone, which passes it on, the child ending at the end of its current core call and
          * killed if it still runs GRACE_SECONDS (30 s) later or at a second interrupt; on Linux
          * the child ends with its runner, so a runner killed outright leaves no process holding
          * the lock.
         */
        @ObligationMeta {
            source = "SYSTEM.md 3.2 core_backend.py (scripts/run_scenario.py, prompt 108: the child's session, GRACE_SECONDS, PR_SET_PDEATHSIG)";
        }
    }

    requirement def <'OBL-V01-2'> OBL_V01_2 {
        doc /*
          * The frames shall be drawn on a uniform playback clock that ends at the run's end, each
          * instant showing the latest stored frame at or before it and the flow state in force at
          * that time, which changes at the events' edges, with the room at its true proportion in
          * the domain's coordinates.
         */
        @ObligationMeta {
            source = "SYSTEM.md 3.2 scenarios.py and mesh.py (scripts/visual_frames.py, prompt 109); 3.3 Coordinate system (consistent across mesh, boundary, solver, and visualization)";
        }
    }

    requirement def <'OBL-V02-1'> OBL_V02_1 {
        doc /*
          * Each class's deposited share shall be read from the run file's last budgets, the
          * deposited over what was supplied, and is not a number where nothing was supplied.
         */
        @ObligationMeta {
            source = "SYSTEM.md 2.5 REQ-V02 (Verified By: the deposited shares from the run files' last budgets); 3.2 config.py (scripts/visual_frames.py)";
        }
    }

    requirement def <'OBL-V03-1'> OBL_V03_1 {
        doc /*
          * A sensor shall be drawn on where the channel shown reads at or above its limit at the
          * sensor's cell, the channel the sum of its classes as the monitor sums it, each layout
          * reading its own cells in order; the layouts' first alarms shall be read from the
          * step-resolved arrival maps by placement's latency rule, a per-class map refused, and a
          * room that starts dirty prints no latency.
         */
        @ObligationMeta {
            source = "SYSTEM.md 2.5 REQ-V03 (Verified By: tests/test_visualize.py); 3.2 config.py, mesh.py and placement.py (scripts/visual_frames.py, prompt 109: sensors, class_thresholds, latency)";
        }
    }

    /* --- Which function or part satisfies what (prompt 115: a capability by a function of
     * CFD_Logical::tool, a design constraint by a part of CFD_Architecture::sim) --- */

    satisfy requirement t01 : REQ_T01 by tool.carryTheParticles;
    satisfy requirement t02 : REQ_T02 by tool.carryTheParticles;
    satisfy requirement t03 : REQ_T03 by tool.carryTheParticles;
    satisfy requirement t04 : REQ_T04 by tool.carryTheParticles;
    satisfy requirement t05 : REQ_T05 by tool.carryTheParticles;
    satisfy requirement t06 : REQ_T06 by sim.solver_transport;
    satisfy requirement t07 : REQ_T07 by tool.carryTheParticles;
    satisfy requirement t08 : REQ_T08 by tool.carryTheParticles;
    satisfy requirement t09 : REQ_T09 by tool.carryTheParticles;
    satisfy requirement t10 : REQ_T10 by tool.carryTheParticles;
    satisfy requirement t11 : REQ_T11 by tool.carryTheParticles;
    satisfy requirement t12 : REQ_T12 by tool.carryTheParticles;
    satisfy requirement t13 : REQ_T13 by tool.carryTheParticles;
    satisfy requirement t14 : REQ_T14 by tool.carryTheParticles;
    satisfy requirement a06 : REQ_A06 by tool.watchTheSensors;
    satisfy requirement n01 : REQ_N01 by sim.solver_transport;

    satisfy requirement oblT01_1 : OBL_T01_1 by tool.carryTheParticles;
    satisfy requirement oblT01_2 : OBL_T01_2 by tool.carryTheParticles;
    satisfy requirement oblT01_3 : OBL_T01_3 by tool.carryTheParticles;
    satisfy requirement oblT01_4 : OBL_T01_4 by tool.carryTheParticles;
    satisfy requirement oblT01_5 : OBL_T01_5 by tool.carryTheParticles;
    satisfy requirement oblT03_1 : OBL_T03_1 by tool.carryTheParticles;
    satisfy requirement oblT03_2 : OBL_T03_2 by tool.carryTheParticles;
    satisfy requirement oblT05_1 : OBL_T05_1 by tool.carryTheParticles;
    satisfy requirement oblT05_2 : OBL_T05_2 by tool.carryTheParticles;
    satisfy requirement oblT05_3 : OBL_T05_3 by tool.carryTheParticles;
    satisfy requirement oblT05_3_by_runAScenario : OBL_T05_3 by tool.runAScenario;
    satisfy requirement oblT05_4 : OBL_T05_4 by tool.carryTheParticles;
    satisfy requirement oblT05_5 : OBL_T05_5 by tool.carryTheParticles;
    satisfy requirement oblT05_5_by_runAScenario : OBL_T05_5 by tool.runAScenario;
    satisfy requirement oblT05_6 : OBL_T05_6 by tool.carryTheParticles;
    satisfy requirement oblT05_7 : OBL_T05_7 by tool.recordAndPresent;
    satisfy requirement oblT09_1 : OBL_T09_1 by tool.carryTheParticles;
    satisfy requirement oblT09_2 : OBL_T09_2 by tool.carryTheParticles;
    satisfy requirement oblT10_1 : OBL_T10_1 by tool.carryTheParticles;
    satisfy requirement oblT12_1 : OBL_T12_1 by tool.carryTheParticles;
    satisfy requirement oblT12_2 : OBL_T12_2 by tool.carryTheParticles;
    satisfy requirement oblN01_1 : OBL_N01_1 by sim.time_integration;
    satisfy requirement oblA06_1 : OBL_A06_1 by tool.runAScenario;
    satisfy requirement oblA06_1_by_watchTheSensors : OBL_A06_1 by tool.watchTheSensors;
    satisfy requirement oblS12_1_1 : OBL_S12_1_1 by tool.carryTheParticles;
    satisfy requirement oblS15_1 : OBL_S15_1 by sim.scalar_scheme;
    satisfy requirement oblS16_1 : OBL_S16_1 by sim.solver_transport;
    satisfy requirement oblA01_1 : OBL_A01_1 by tool.watchTheSensors;
    satisfy requirement oblA01_2 : OBL_A01_2 by tool.watchTheSensors;
    satisfy requirement oblA02_1 : OBL_A02_1 by tool.watchTheSensors;
    satisfy requirement oblA03_1 : OBL_A03_1 by tool.watchTheSensors;
    satisfy requirement oblA03_1_by_runAScenario : OBL_A03_1 by tool.runAScenario;
    satisfy requirement oblA03_2 : OBL_A03_2 by tool.recordAndPresent;
    satisfy requirement oblA03_2_by_watchTheSensors : OBL_A03_2 by tool.watchTheSensors;
    satisfy requirement oblA04_1 : OBL_A04_1 by tool.watchTheSensors;
    satisfy requirement oblA04_2 : OBL_A04_2 by tool.watchTheSensors;
    satisfy requirement oblA04_3 : OBL_A04_3 by tool.runAScenario;
    satisfy requirement oblA04_3_by_watchTheSensors : OBL_A04_3 by tool.watchTheSensors;
    satisfy requirement oblV01_1 : OBL_V01_1 by tool.recordAndPresent;
    satisfy requirement oblV01_1_by_carryTheParticles : OBL_V01_1 by tool.carryTheParticles;
    satisfy requirement t15 : REQ_T15 by tool.carryTheParticles;
    satisfy requirement t16 : REQ_T16 by tool.runAScenario;
    satisfy requirement t17 : REQ_T17 by tool.runAScenario;
    satisfy requirement t18 : REQ_T18 by tool.recordAndPresent;
    satisfy requirement t19 : REQ_T19 by tool.runAScenario;
    satisfy requirement t20 : REQ_T20 by tool.recordAndPresent;
    satisfy requirement t21 : REQ_T21 by tool.runAScenario;
    satisfy requirement t22 : REQ_T22 by tool.recordAndPresent;
    satisfy requirement t23 : REQ_T23 by tool.runAScenario;
    satisfy requirement a08 : REQ_A08 by tool.watchTheSensors;
    satisfy requirement t24 : REQ_T24 by sim.io_manager;

    satisfy requirement d01 : REQ_D01 by tool.supportDecisions;
    satisfy requirement d02 : REQ_D02 by tool.supportDecisions;
    satisfy requirement d03 : REQ_D03 by tool.supportDecisions;
    satisfy requirement d04 : REQ_D04 by tool.supportDecisions;
    satisfy requirement d05 : REQ_D05 by tool.supportDecisions;
    satisfy requirement d06 : REQ_D06 by tool.supportDecisions;
    satisfy requirement d07 : REQ_D07 by sim.decision_page;
    satisfy requirement d08 : REQ_D08 by tool.supportDecisions;
    satisfy requirement d09 : REQ_D09 by tool.supportDecisions;

    satisfy requirement u01 : REQ_U01 by tool.supportDecisions;
    satisfy requirement u02 : REQ_U02 by tool.supportDecisions;
    satisfy requirement u03 : REQ_U03 by tool.supportDecisions;
    satisfy requirement u04 : REQ_U04 by tool.supportDecisions;
    satisfy requirement u05 : REQ_U05 by tool.supportDecisions;

    satisfy requirement v04 : REQ_V04 by tool.recordAndPresent;

    satisfy requirement c01 : REQ_C01 by tool.defineTheRoom;
    satisfy requirement c02 : REQ_C02 by tool.defineTheRoom;
    satisfy requirement c03 : REQ_C03 by tool.defineTheRoom;
    satisfy requirement c04 : REQ_C04 by tool.defineTheRoom;
    satisfy requirement s07 : REQ_S07 by sim.staggered;
    satisfy requirement s11 : REQ_S11 by sim.mesh;
    satisfy requirement s12_1 : REQ_S12_1 by tool.defineTheRoom;

    satisfy requirement oblC01_1 : OBL_C01_1 by tool.defineTheRoom;
    satisfy requirement oblC01_2 : OBL_C01_2 by tool.defineTheRoom;
    satisfy requirement oblC01_3 : OBL_C01_3 by tool.defineTheRoom;
    satisfy requirement oblC01_4 : OBL_C01_4 by tool.defineTheRoom;
    satisfy requirement oblC02_1 : OBL_C02_1 by tool.defineTheRoom;
    satisfy requirement oblC02_2 : OBL_C02_2 by tool.defineTheRoom;
    satisfy requirement oblC02_3 : OBL_C02_3 by tool.defineTheRoom;
    satisfy requirement oblC02_4 : OBL_C02_4 by tool.defineTheRoom;
    satisfy requirement oblC02_5 : OBL_C02_5 by tool.defineTheRoom;
    satisfy requirement oblC02_6 : OBL_C02_6 by tool.defineTheRoom;
    satisfy requirement oblC02_7 : OBL_C02_7 by tool.defineTheRoom;
    satisfy requirement oblC02_8 : OBL_C02_8 by tool.defineTheRoom;
    satisfy requirement oblC02_9 : OBL_C02_9 by tool.defineTheRoom;
    satisfy requirement oblC02_10 : OBL_C02_10 by tool.defineTheRoom;
    satisfy requirement oblC02_11 : OBL_C02_11 by tool.defineTheRoom;
    satisfy requirement oblC02_12 : OBL_C02_12 by tool.defineTheRoom;
    satisfy requirement oblC02_13 : OBL_C02_13 by tool.defineTheRoom;
    satisfy requirement oblC02_14 : OBL_C02_14 by tool.defineTheRoom;
    satisfy requirement oblC03_1 : OBL_C03_1 by tool.defineTheRoom;
    satisfy requirement oblC03_2 : OBL_C03_2 by tool.defineTheRoom;
    satisfy requirement oblC04_1 : OBL_C04_1 by tool.defineTheRoom;
    satisfy requirement oblS07_1 : OBL_S07_1 by sim.staggered;
    satisfy requirement oblS07_2 : OBL_S07_2 by sim.staggered;
    satisfy requirement oblS11_1 : OBL_S11_1 by sim.mesh;
    satisfy requirement oblS11_2 : OBL_S11_2 by sim.mesh;
    satisfy requirement oblS12_1_2 : OBL_S12_1_2 by tool.defineTheRoom;
    satisfy requirement oblS12_1_3 : OBL_S12_1_3 by tool.defineTheRoom;
    satisfy requirement oblS12_1_4 : OBL_S12_1_4 by tool.representTheRoomOnAGrid;
    satisfy requirement oblS12_1_5 : OBL_S12_1_5 by tool.defineTheRoom;
    satisfy requirement oblS12_1_6 : OBL_S12_1_6 by tool.representTheRoomOnAGrid;
    satisfy requirement oblS13_1 : OBL_S13_1 by sim.staggered;

    satisfy requirement s07_by_solver_staggered : REQ_S07 by sim.solver_staggered;
    satisfy requirement s07_by_momentum : REQ_S07 by sim.momentum;
    satisfy requirement s01 : REQ_S01 by tool.solveTheAirflow;
    satisfy requirement s02 : REQ_S02 by tool.solveTheAirflow;
    satisfy requirement s03 : REQ_S03 by tool.solveTheAirflow;
    satisfy requirement s04 : REQ_S04 by tool.solveTheAirflow;
    satisfy requirement s05 : REQ_S05 by sim.solver_staggered;
    satisfy requirement s08 : REQ_S08 by sim.pressure;
    satisfy requirement s08_by_multigrid : REQ_S08 by sim.multigrid;
    satisfy requirement s09 : REQ_S09 by sim.momentum;
    satisfy requirement s10 : REQ_S10 by sim.solver_staggered;
    satisfy requirement s10_by_config : REQ_S10 by sim.config;
    satisfy requirement s12 : REQ_S12 by sim.boundary_staggered;
    satisfy requirement s13 : REQ_S13 by sim.solver_staggered;
    satisfy requirement s14 : REQ_S14 by sim.turbulence;
    satisfy requirement s15 : REQ_S15 by sim.turbulence;
    satisfy requirement s15_by_solver_staggered : REQ_S15 by sim.solver_staggered;
    satisfy requirement s16 : REQ_S16 by sim.solver_staggered;
    satisfy requirement s16_by_solver_transport : REQ_S16 by sim.solver_transport;
    satisfy requirement s17 : REQ_S17 by sim.turbulence;
    satisfy requirement s18 : REQ_S18 by tool.solveTheAirflow;
    satisfy requirement n04 : REQ_N04 by sim.solver_staggered;

    satisfy requirement oblS12_1 : OBL_S12_1 by sim.boundary_staggered;
    satisfy requirement oblS12_2 : OBL_S12_2 by sim.boundary_staggered;
    satisfy requirement oblS12_3 : OBL_S12_3 by sim.boundary_staggered;
    satisfy requirement oblS12_4 : OBL_S12_4 by sim.boundary_staggered;
    satisfy requirement oblS12_5 : OBL_S12_5 by sim.momentum;
    satisfy requirement oblS18_1 : OBL_S18_1 by tool.solveTheAirflow;
    satisfy requirement oblS12_1_7 : OBL_S12_1_7 by tool.solveTheAirflow;
    satisfy requirement oblS09_1 : OBL_S09_1 by sim.momentum;
    satisfy requirement oblS09_2 : OBL_S09_2 by sim.momentum;
    satisfy requirement oblS09_3 : OBL_S09_3 by sim.momentum;
    satisfy requirement oblS14_1 : OBL_S14_1 by sim.momentum;
    satisfy requirement oblS17_1 : OBL_S17_1 by sim.momentum;
    satisfy requirement oblN04_1 : OBL_N04_1 by sim.momentum;
    satisfy requirement oblS04_1 : OBL_S04_1 by tool.solveTheAirflow;
    satisfy requirement oblS08_1 : OBL_S08_1 by sim.pressure;
    satisfy requirement oblS08_2 : OBL_S08_2 by sim.pressure;
    satisfy requirement oblS08_3 : OBL_S08_3 by sim.pressure;
    satisfy requirement oblS08_4 : OBL_S08_4 by sim.multigrid;
    satisfy requirement oblS08_5 : OBL_S08_5 by sim.multigrid;
    satisfy requirement oblS05_1 : OBL_S05_1 by sim.solver_staggered;
    satisfy requirement oblS01_1 : OBL_S01_1 by tool.solveTheAirflow;
    satisfy requirement oblS13_2 : OBL_S13_2 by sim.solver_staggered;
    satisfy requirement oblS05_2 : OBL_S05_2 by sim.solver_staggered;
    satisfy requirement oblS16_2 : OBL_S16_2 by sim.solver_staggered;
    satisfy requirement oblN04_2 : OBL_N04_2 by sim.solver_staggered;
    satisfy requirement oblS01_2 : OBL_S01_2 by tool.solveTheAirflow;
    satisfy requirement oblS01_3 : OBL_S01_3 by tool.solveTheAirflow;
    satisfy requirement oblS15_2 : OBL_S15_2 by sim.turbulence;
    satisfy requirement oblS14_2 : OBL_S14_2 by sim.turbulence;
    satisfy requirement oblS14_3 : OBL_S14_3 by sim.turbulence;
    satisfy requirement oblS17_2 : OBL_S17_2 by sim.turbulence;
    satisfy requirement oblS14_4 : OBL_S14_4 by sim.solver_staggered;
    satisfy requirement oblN04_3 : OBL_N04_3 by sim.forces;

    satisfy requirement a01 : REQ_A01 by tool.watchTheSensors;
    satisfy requirement a02 : REQ_A02 by tool.watchTheSensors;
    satisfy requirement a03 : REQ_A03 by tool.watchTheSensors;
    satisfy requirement a04 : REQ_A04 by tool.watchTheSensors;
    satisfy requirement a05 : REQ_A05 by tool.supportDecisions;
    satisfy requirement a07 : REQ_A07 by tool.supportDecisions;

    satisfy requirement oblT16_1 : OBL_T16_1 by tool.runAScenario;
    satisfy requirement oblT16_2 : OBL_T16_2 by tool.runAScenario;
    satisfy requirement oblT16_3 : OBL_T16_3 by tool.runAScenario;
    satisfy requirement oblT16_4 : OBL_T16_4 by tool.runAScenario;
    satisfy requirement oblT17_1 : OBL_T17_1 by tool.runAScenario;
    satisfy requirement oblA05_1 : OBL_A05_1 by tool.supportDecisions;
    satisfy requirement oblA05_2 : OBL_A05_2 by tool.supportDecisions;
    satisfy requirement oblA05_3 : OBL_A05_3 by tool.supportDecisions;
    satisfy requirement oblA05_4 : OBL_A05_4 by tool.supportDecisions;
    satisfy requirement oblA05_5 : OBL_A05_5 by tool.supportDecisions;
    satisfy requirement oblA05_6 : OBL_A05_6 by tool.supportDecisions;
    satisfy requirement oblA03_3 : OBL_A03_3 by tool.supportDecisions;
    satisfy requirement oblA07_1 : OBL_A07_1 by tool.supportDecisions;
    satisfy requirement oblA07_2 : OBL_A07_2 by tool.supportDecisions;
    satisfy requirement oblA07_3 : OBL_A07_3 by tool.supportDecisions;
    satisfy requirement oblS06_1 : OBL_S06_1 by sim.device_lock;

    satisfy requirement s06 : REQ_S06 by sim.solver_staggered;
    satisfy requirement s06_by_solver_transport : REQ_S06 by sim.solver_transport;
    satisfy requirement s06_by_cpu_core : REQ_S06 by sim.cpu_core;
    satisfy requirement s06_by_device_core : REQ_S06 by sim.device_core;
    satisfy requirement s06_by_march_records : REQ_S06 by sim.march_records;
    satisfy requirement v01 : REQ_V01 by tool.recordAndPresent;
    satisfy requirement v02 : REQ_V02 by tool.recordAndPresent;
    satisfy requirement v03 : REQ_V03 by tool.recordAndPresent;
    satisfy requirement n02 : REQ_N02 by tool.carryTheParticles;
    satisfy requirement n03 : REQ_N03 by sim.cpu_core;
    satisfy requirement n03_by_device_core : REQ_N03 by sim.device_core;
    satisfy requirement n03_by_march_records : REQ_N03 by sim.march_records;

    satisfy requirement oblN03_1 : OBL_N03_1 by sim.cpu_core;
    satisfy requirement oblN03_2 : OBL_N03_2 by sim.cpu_core;
    satisfy requirement oblN03_3 : OBL_N03_3 by sim.cpu_core;
    satisfy requirement oblN03_3_by_core_backend : OBL_N03_3 by sim.core_backend;
    satisfy requirement oblN03_4 : OBL_N03_4 by sim.cpu_core;
    satisfy requirement oblN03_4_by_core_backend : OBL_N03_4 by sim.core_backend;
    satisfy requirement oblN03_5 : OBL_N03_5 by sim.cpu_core;
    satisfy requirement oblN03_5_by_device_core : OBL_N03_5 by sim.device_core;
    satisfy requirement oblN03_6 : OBL_N03_6 by sim.device_core;
    satisfy requirement oblN03_7 : OBL_N03_7 by sim.cpu_core;
    satisfy requirement oblN03_7_by_device_core : OBL_N03_7 by sim.device_core;
    satisfy requirement oblS06_2 : OBL_S06_2 by sim.core_backend;
    satisfy requirement oblS06_3 : OBL_S06_3 by sim.core_backend;
    satisfy requirement oblS06_4 : OBL_S06_4 by sim.cpu_core;
    satisfy requirement oblS06_4_by_core_backend : OBL_S06_4 by sim.core_backend;
    satisfy requirement oblS06_5 : OBL_S06_5 by sim.core_backend;
    satisfy requirement oblS06_5_by_device_core : OBL_S06_5 by sim.device_core;
    satisfy requirement oblS06_6 : OBL_S06_6 by sim.run_scenario;
    satisfy requirement oblS06_7 : OBL_S06_7 by sim.run_scenario;
    satisfy requirement oblV01_2 : OBL_V01_2 by tool.recordAndPresent;
    satisfy requirement oblV02_1 : OBL_V02_1 by tool.recordAndPresent;
    satisfy requirement oblV03_1 : OBL_V03_1 by tool.recordAndPresent;

    /* --- Each obligation under its parent --- */

    #derivation connection t01_obligations {
        end #original ::> t01;
        end #derive ::> oblT01_1;
        end #derive ::> oblT01_2;
        end #derive ::> oblT01_3;
        end #derive ::> oblT01_4;
        end #derive ::> oblT01_5;
    }

    #derivation connection t03_obligations {
        end #original ::> t03;
        end #derive ::> oblT03_1;
        end #derive ::> oblT03_2;
    }

    #derivation connection t05_obligations {
        end #original ::> t05;
        end #derive ::> oblT05_1;
        end #derive ::> oblT05_2;
        end #derive ::> oblT05_3;
        end #derive ::> oblT05_4;
        end #derive ::> oblT05_5;
        end #derive ::> oblT05_6;
        end #derive ::> oblT05_7;
    }

    #derivation connection t09_obligations {
        end #original ::> t09;
        end #derive ::> oblT09_1;
        end #derive ::> oblT09_2;
    }

    #derivation connection t10_obligations {
        end #original ::> t10;
        end #derive ::> oblT10_1;
    }

    #derivation connection t12_obligations {
        end #original ::> t12;
        end #derive ::> oblT12_1;
        end #derive ::> oblT12_2;
    }

    #derivation connection n01_obligations {
        end #original ::> n01;
        end #derive ::> oblN01_1;
    }

    #derivation connection a06_obligations {
        end #original ::> a06;
        end #derive ::> oblA06_1;
    }

    #derivation connection c01_obligations {
        end #original ::> c01;
        end #derive ::> oblC01_1;
        end #derive ::> oblC01_2;
        end #derive ::> oblC01_3;
        end #derive ::> oblC01_4;
    }

    #derivation connection c02_obligations {
        end #original ::> c02;
        end #derive ::> oblC02_1;
        end #derive ::> oblC02_2;
        end #derive ::> oblC02_3;
        end #derive ::> oblC02_4;
        end #derive ::> oblC02_5;
        end #derive ::> oblC02_6;
        end #derive ::> oblC02_7;
        end #derive ::> oblC02_8;
        end #derive ::> oblC02_9;
        end #derive ::> oblC02_10;
        end #derive ::> oblC02_11;
        end #derive ::> oblC02_12;
        end #derive ::> oblC02_13;
        end #derive ::> oblC02_14;
    }

    #derivation connection c03_obligations {
        end #original ::> c03;
        end #derive ::> oblC03_1;
        end #derive ::> oblC03_2;
    }

    #derivation connection c04_obligations {
        end #original ::> c04;
        end #derive ::> oblC04_1;
    }

    #derivation connection s07_obligations {
        end #original ::> s07;
        end #derive ::> oblS07_1;
        end #derive ::> oblS07_2;
    }

    #derivation connection s11_obligations {
        end #original ::> s11;
        end #derive ::> oblS11_1;
        end #derive ::> oblS11_2;
    }

    #derivation connection s12_1_obligations {
        end #original ::> s12_1;
        end #derive ::> oblS12_1_1;
        end #derive ::> oblS12_1_2;
        end #derive ::> oblS12_1_3;
        end #derive ::> oblS12_1_4;
        end #derive ::> oblS12_1_5;
        end #derive ::> oblS12_1_6;
        end #derive ::> oblS12_1_7;
    }

    #derivation connection s01_obligations {
        end #original ::> s01;
        end #derive ::> oblS01_1;
        end #derive ::> oblS01_2;
        end #derive ::> oblS01_3;
    }

    #derivation connection s04_obligations {
        end #original ::> s04;
        end #derive ::> oblS04_1;
    }

    #derivation connection s05_obligations {
        end #original ::> s05;
        end #derive ::> oblS05_1;
        end #derive ::> oblS05_2;
    }

    #derivation connection s08_obligations {
        end #original ::> s08;
        end #derive ::> oblS08_1;
        end #derive ::> oblS08_2;
        end #derive ::> oblS08_3;
        end #derive ::> oblS08_4;
        end #derive ::> oblS08_5;
    }

    #derivation connection s09_obligations {
        end #original ::> s09;
        end #derive ::> oblS09_1;
        end #derive ::> oblS09_2;
        end #derive ::> oblS09_3;
    }

    #derivation connection s12_obligations {
        end #original ::> s12;
        end #derive ::> oblS12_1;
        end #derive ::> oblS12_2;
        end #derive ::> oblS12_3;
        end #derive ::> oblS12_4;
        end #derive ::> oblS12_5;
    }

    #derivation connection s13_obligations {
        end #original ::> s13;
        end #derive ::> oblS13_1;
        end #derive ::> oblS13_2;
    }

    #derivation connection s14_obligations {
        end #original ::> s14;
        end #derive ::> oblS14_1;
        end #derive ::> oblS14_2;
        end #derive ::> oblS14_3;
        end #derive ::> oblS14_4;
    }

    #derivation connection s15_obligations {
        end #original ::> s15;
        end #derive ::> oblS15_1;
        end #derive ::> oblS15_2;
    }

    #derivation connection s16_obligations {
        end #original ::> s16;
        end #derive ::> oblS16_1;
        end #derive ::> oblS16_2;
    }

    #derivation connection s17_obligations {
        end #original ::> s17;
        end #derive ::> oblS17_1;
        end #derive ::> oblS17_2;
    }

    #derivation connection s18_obligations {
        end #original ::> s18;
        end #derive ::> oblS18_1;
    }

    #derivation connection n04_obligations {
        end #original ::> n04;
        end #derive ::> oblN04_1;
        end #derive ::> oblN04_2;
        end #derive ::> oblN04_3;
    }

    #derivation connection a01_obligations {
        end #original ::> a01;
        end #derive ::> oblA01_1;
        end #derive ::> oblA01_2;
    }

    #derivation connection a02_obligations {
        end #original ::> a02;
        end #derive ::> oblA02_1;
    }

    #derivation connection a03_obligations {
        end #original ::> a03;
        end #derive ::> oblA03_1;
        end #derive ::> oblA03_2;
        end #derive ::> oblA03_3;
    }

    #derivation connection a04_obligations {
        end #original ::> a04;
        end #derive ::> oblA04_1;
        end #derive ::> oblA04_2;
        end #derive ::> oblA04_3;
    }

    #derivation connection a05_obligations {
        end #original ::> a05;
        end #derive ::> oblA05_1;
        end #derive ::> oblA05_2;
        end #derive ::> oblA05_3;
        end #derive ::> oblA05_4;
        end #derive ::> oblA05_5;
        end #derive ::> oblA05_6;
    }

    #derivation connection a07_obligations {
        end #original ::> a07;
        end #derive ::> oblA07_1;
        end #derive ::> oblA07_2;
        end #derive ::> oblA07_3;
    }

    #derivation connection t16_scenario_obligations {
        end #original ::> t16;
        end #derive ::> oblT16_1;
        end #derive ::> oblT16_2;
        end #derive ::> oblT16_3;
        end #derive ::> oblT16_4;
    }

    #derivation connection t17_scenario_obligations {
        end #original ::> t17;
        end #derive ::> oblT17_1;
    }

    #derivation connection s06_obligations {
        end #original ::> s06;
        end #derive ::> oblS06_1;
        end #derive ::> oblS06_2;
        end #derive ::> oblS06_3;
        end #derive ::> oblS06_4;
        end #derive ::> oblS06_5;
        end #derive ::> oblS06_6;
        end #derive ::> oblS06_7;
    }

    #derivation connection v01_obligations {
        end #original ::> v01;
        end #derive ::> oblV01_1;
        end #derive ::> oblV01_2;
    }

    #derivation connection v02_obligations {
        end #original ::> v02;
        end #derive ::> oblV02_1;
    }

    #derivation connection v03_obligations {
        end #original ::> v03;
        end #derive ::> oblV03_1;
    }

    #derivation connection n03_obligations {
        end #original ::> n03;
        end #derive ::> oblN03_1;
        end #derive ::> oblN03_2;
        end #derive ::> oblN03_3;
        end #derive ::> oblN03_4;
        end #derive ::> oblN03_5;
        end #derive ::> oblN03_6;
        end #derive ::> oblN03_7;
    }
}
