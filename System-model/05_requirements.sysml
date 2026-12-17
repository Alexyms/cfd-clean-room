package CFD_Requirements {
    doc /*
     * The requirements of the slices that have landed, carried from docs/SYSTEM.md section 2 word
     * for word (ADR-019 B and H.3): each requirement's statement is its documentation, its
     * rationale with the dated history of its amendments is the documentation named rationale, and
     * the register's own account of what verifies it is the documentation named verifiedBy. Each
     * keeps its status. The suite compares the three with SYSTEM.md's row while SYSTEM.md still
     * holds it. The requirements raised from obligations on 2026-12-11 (Alex) have no row
     * there: the model is their only copy.
     *
     * Below them are the obligations: what a part takes on at a boundary, stated in SYSTEM.md's
     * interface contracts and cascade rules, each a requirement derived from its parent and each
     * with a verification case (CFD_Verification). An obligation whose parent requirement the
     * model does not hold yet names it as pending; one whose origin is a decision record and no
     * requirement of the register names the record.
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
         * The particles module shall compute gravitational and diffusional deposition velocity for
         * each size class, parameterized by boundary layer thickness and surface orientation (floor,
         * ceiling, wall).
         */
        doc rationale /*
         * Deposition velocity is a boundary condition input for the transport solver. Floor deposition
         * includes gravitational settling; ceiling and wall deposition are diffusion-only.
         */
        doc verifiedBy /*
         * VAL-010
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

    /* --- Decision tools (Alex, 2026-12-11; REQ-D08 2026-12-15): REQ-D01 to REQ-D08 --- */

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
         * user gives.
         */
        doc rationale /*
         * Greedy is a stated heuristic, not an optimum; the page shows the user's own layout against
         * it. Added 2026-12-11 (Alex).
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
         * of likely releases a layout of a given count detects, and the time for the whole room to
         * fall back below its own class limit, with the share of releases that never exceeded it
         * shown beside.
         */
        doc rationale /*
         * Most clean rooms are ordinary rooms converted, with mixing supply and wall returns, not
         * purpose-built unidirectional rooms (Alex, 2026-12-15). A comparison on raw concentrations
         * across rooms of different classes would mislead. Added 2026-12-15 (Alex). Waiting on
         * a second room: the adapted room is parked until 3D (Alex, 2026-12-16), and its case
         * VC-D08 is pending on it.
         */
        doc verifiedBy /*
         * test (records of two rooms read by the reference and the page; the comparison's measures
         * equal the reference's for each room); inspection (the page names each room's class).
         */
        @ReqMeta { status = RequirementStatus::accepted; kind = RequirementKind::capability; }
    }

    /* --- Usability (Alex, 2026-12-14): REQ-U01 to REQ-U04 --- */

    requirement def <'REQ-U01'> REQ_U01 {
        doc /*
         * Each of the four answers shall be stated on the page as one plain sentence carrying its
         * number and unit, above the map that supports it (for example: "These 4 sensors detect N%
         * of likely releases. The best 4 detect M%.", with the numbers the page computes).
         */
        doc rationale /*
         * The reader acts on the number; the map is the evidence. A director should not have to read
         * a colour scale to get the answer. Added 2026-12-14 (Alex).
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
         * SOLID: never the domain's top or bottom faces, and never a face of an obstacle.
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
            pendingParent = "REQ-S15";
        }
    }

    requirement def <'OBL-S16-1'> OBL_S16_1 {
        doc /*
         * A step called without an eddy viscosity field, or with a field of zeros, shall be the
         * laminar step bit for bit.
         */
        @ObligationMeta {
            source = "SYSTEM.md 4 solver_transport.py (solve_timestep); 3.2 solver_transport.py";
            pendingParent = "REQ-S16";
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
            pendingParent = "REQ-A01";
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
            pendingParent = "REQ-A01";
        }
    }

    requirement def <'OBL-A02-1'> OBL_A02_1 {
        doc /*
         * A sensor shall read the cell that contains it, the one below or to the left of it when it
         * sits on a face, and a sensor in a SOLID cell shall be refused.
         */
        @ObligationMeta {
            source = "SYSTEM.md 4 monitor.py (sensor_cells); 4 time_integration.py (sensor_cells); 3.2 monitor.py";
            pendingParent = "REQ-A02";
        }
    }

    requirement def <'OBL-A03-1'> OBL_A03_1 {
        doc /*
         * A channel's reading shall be the sum of its class and every class of a larger diameter, and
         * the monitor, the arrival maps and the recovery shall compare that sum with the threshold.
         */
        @ObligationMeta {
            source = "SYSTEM.md 4 monitor.py (update; channel_sums); 4 time_integration.py (prompt 81); 3.2 monitor.py";
            pendingParent = "REQ-A03";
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
            pendingParent = "REQ-A03";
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
            pendingParent = "REQ-A04";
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
            pendingParent = "REQ-A04";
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
            pendingParent = "REQ-A04";
        }
    }

    requirement def <'OBL-V01-1'> OBL_V01_1 {
        doc /*
         * The run file's transport group shall keep the animation history's keys (steps, times and one
         * stack of fields per class), so that the visualisation reads one format.
         */
        @ObligationMeta {
            source = "SYSTEM.md 4 solver_transport.py (FieldHistory); 3.2 io_manager.py; 3.2 solver_transport.py";
            pendingParent = "REQ-V01";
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
            pendingParent = "REQ-S13";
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

    satisfy requirement u01 : REQ_U01 by tool.supportDecisions;
    satisfy requirement u02 : REQ_U02 by tool.supportDecisions;
    satisfy requirement u03 : REQ_U03 by tool.supportDecisions;
    satisfy requirement u04 : REQ_U04 by tool.supportDecisions;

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
    }
}
