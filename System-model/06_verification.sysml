package CFD_Verification {
    doc /*
     * The verification cases of the requirements and obligations the model holds. A case names its
     * tests and nothing else of their outcome: whether they passed is read from the test run's own
     * JUnit XML by scripts/sysml_tool.py, never typed here (ADR-019 D.3). A case run on the
     * machine of record names the report or the harness row that holds its result, and a case
     * settled at review names the rule the reviewer applies.
     *
     * The cases named VAL are the validation rows of docs/PROJECT_PLAN.md; the cases named VC
     * settle a requirement of the register by its unit and integration tests, or one obligation,
     * whose identifier the case's carries.
     */

    private import ScalarValues::*;
    private import CFD_Types::*;
    private import CFD_Architecture::*;
    private import CFD_Requirements::*;

    /* --- The register's requirements --- */

    verification def <'VAL-003'> VAL003_PureDiffusion {
        doc /*
         * Pure diffusion of a Gaussian against the heat kernel: the relative L2 error below 1%.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = "tests/test_diffusion.py";
        }
        subject system : CleanRoomSimulation;
        objective {
            verify t01;
            verify t04;
            verify t07;
        }
    }

    verification def <'VAL-004'> VAL004_PulseAdvection {
        doc /*
         * A pulse advected in an oblique channel and in a rotating flow: the peak, the shape and the
         * centroid kept, and no cell below zero.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = "tests/test_advection.py";
        }
        subject system : CleanRoomSimulation;
        objective {
            verify t01;
            verify t08;
            verify t12;
        }
    }

    verification def <'VAL-005'> VAL005_SettlingVelocity {
        doc /*
         * The Stokes settling velocity of every class within 0.1% of the analytical value.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = "tests/test_particles.py::TestSettlingVelocityValidation";
        }
        subject system : CleanRoomSimulation;
        objective {
            verify t03;
        }
    }

    verification def <'VAL-006'> VAL006_DiffusionCoefficient {
        doc /*
         * The Brownian diffusion coefficient of every class within 0.1% of the analytical value.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = "tests/test_particles.py::TestDiffusionCoefficientValidation";
        }
        subject system : CleanRoomSimulation;
        objective {
            verify t04;
        }
    }

    verification def <'VAL-007'> VAL007_MassConservation {
        doc /*
         * The solver's own budget closes on an arbitrary face field and on the VAL-001 faces, with and
         * without an eddy viscosity field.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = "tests/test_conservation.py";
        }
        subject system : CleanRoomSimulation;
        objective {
            verify t05;
            verify t13;
            verify s04;
        }
    }

    verification def <'VAL-009'> VAL009_AlertAtTheCrossingStep {
        doc /*
         * The alert's step is the crossing step, and the fields the monitor reads are not writeable
         * and are unchanged across every update of a run.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = "tests/test_alert_latency.py";
        }
        subject system : CleanRoomSimulation;
        objective {
            verify a06;
            verify a01;
        }
    }

    verification def <'VAL-010'> VAL010_DepositionVelocity {
        doc /*
         * The deposition velocity by surface within 0.1% of the analytical values: Lai and
         * Nazaroff's Table 2 forms, at three friction velocities and the three orientations
         * (amended 2026-12-19, prompt 121; until then the film's D / delta and v_s + D / delta).
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = "tests/test_particles.py::TestDepositionVelocityValidation";
        }
        subject system : CleanRoomSimulation;
        objective {
            verify t09;
        }
    }

    verification def <'VAL-025'> VAL025_LaiNazaroffDeposition {
        doc /*
         * Deposition against Lai and Nazaroff's model. Inside the paper's range, friction velocities
         * of 0.3 to 3 cm/s at a particle density of 1.0 g/cm^3: the computed deposition velocity
         * for upward, downward and vertical surfaces within 10% of the curves of the paper's
         * figure 4. Above it, to the product's largest friction velocity of 0.28 m/s: the closed
         * forms within 10% of a numerical integration of the paper's equation 11 only, which is
         * beyond the range the paper checks (amended 2026-12-20, prompt 122). This checks the
         * implementation of the model, not deposition in a room; it is a verification case.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = "tests/test_particles.py::TestLaiNazaroffValidation";
        }
        subject system : CleanRoomSimulation;
        objective {
            verify t09;
        }
    }

    verification def <'VAL-011'> VAL011_HepaEfficiency {
        doc /*
         * The HEPA efficiency's interpolation within 0.1% of the algebraic reference.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = "tests/test_particles.py::TestHepaEfficiencyValidation";
        }
        subject system : CleanRoomSimulation;
        objective {
            verify t10;
        }
    }

    verification def <'VAL-012'> VAL012_Constancy {
        doc /*
         * A uniform field stays uniform to the bound the stopping rule's imbalance sets, with and
         * without an eddy viscosity field.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = "tests/test_constancy.py";
        }
        subject system : CleanRoomSimulation;
        objective {
            verify t11;
            verify t13;
            verify s13;
        }
    }

    verification def <'VAL-013'> VAL013_SmithHutton {
        doc /*
         * The Smith and Hutton case stays within its inlet's bounds at every step, with and without an
         * eddy viscosity field; the unlimited face value breaks them.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = "tests/test_smith_hutton.py";
        }
        subject system : CleanRoomSimulation;
        objective {
            verify t12;
            verify t13;
        }
    }

    verification def <'VAL-014'> VAL014_SealedBox {
        doc /*
         * A sealed box loses mass at the settling velocity over its height; the increment on the floor
         * face breaks the line.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = "tests/test_sealed_box.py";
        }
        subject system : CleanRoomSimulation;
        objective {
            verify t03;
            verify t12;
        }
    }

    verification def <'VAL-024'> VAL024_LineSource {
        doc /*
         * A line source in decaying grid turbulence: the plume's width within 20% of the measured one
         * at 20 and 50 mesh lengths on 280x50, with the readers, the allowances, the digitised data
         * and the planted defects.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = (
                "tests/test_line_source.py::TestVal024",
                "tests/test_line_source.py::TestCriterion",
                "tests/test_line_source.py::TestReaders",
                "tests/test_line_source.py::TestReferenceData"
            );
        }
        subject system : CleanRoomSimulation;
        objective {
            verify t14;
            verify s14;
        }
    }

    verification def <'VAL-024-R'> VAL024_HarnessRows {
        doc /*
         * The same comparison on the harness rows of 280x50 and 560x100, run on the machine of record
         * and stored with the benchmarks.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::machineOfRecord;
            tests = "tests/test_line_source.py::TestHarnessRow";
            records = (
                "benchmarks/results.jsonl#val024_280x50",
                "benchmarks/results.jsonl#val024_560x100",
                "docs/reports/phase5_alert_system_report.md"
            );
        }
        subject system : CleanRoomSimulation;
        objective {
            verify t14;
        }
    }

    verification def <'VC-T02'> VC_T02_FiveSizeClasses {
        doc /*
         * The configuration and the particle physics carry the five sizes 0.1, 0.3, 0.5, 1.0 and 5.0
         * um.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = (
                "tests/test_particles.py::TestParticlePhysicsUnit::test_n_classes",
                "tests/test_config.py::TestSimConfigValid::test_particle_attributes"
            );
        }
        subject system : CleanRoomSimulation;
        objective {
            verify t02;
        }
    }

    verification def <'VC-T05'> VC_T05_LeftoverBookedSharedRefused {
        doc /*
         * The leftover's booking, each step's share and the refusal, on the scheme, the solver and a
         * run's window spanning a release; and (prompt 120, AUD-06) the leftover's account, signed
         * and as the running sum of its absolute value, stated apart from the booking's closure.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = (
                "tests/test_conservation_budget.py",
                "tests/test_time_integration.py::TestConservationBudget"
            );
            records = "docs/reports/conservation_budget.md";
        }
        subject system : CleanRoomSimulation;
        objective {
            verify t05;
        }
    }

    verification def <'VC-T06'> VC_T06_ExternalDrift {
        doc /*
         * A drift field is accepted, applied on the interior faces and bounded in the stable step.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = (
                "tests/test_solver_transport.py::TestVExt",
                "tests/test_solver_transport.py::TestStableDt::test_v_ext_enters_the_bound",
                "tests/test_solver_transport.py::TestAdvection::test_v_ext_drifts_a_pulse_at_its_velocity"
            );
        }
        subject system : CleanRoomSimulation;
        objective {
            verify t06;
        }
    }

    verification def <'VC-T06-I'> VC_T06_ExtensionPointKept {
        doc /*
         * Architecture review: the drift parameter stays in the solver's interface though v1 passes
         * none.
         */
        @VerifyMeta {
            method = VerificationMethod::Inspection;
            runsOn = RunsOn::review;
            records = (
                "docs/REVIEW_POLICY.md",
                "CLAUDE.md"
            );
        }
        subject system : CleanRoomSimulation;
        objective {
            verify t06;
        }
    }

    verification def <'VC-T13'> VC_T13_TurbulentDiffusivity {
        doc /*
         * The face diffusivity with an eddy viscosity field: a dense solve with a piecewise
         * diffusivity, the face rule by hand, the refusals, positivity, and the path without a field.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = (
                "tests/test_scalar_scheme.py::TestPiecewiseDiffusivity",
                "tests/test_solver_transport.py::TestEddyViscosityFaceRule",
                "tests/test_solver_transport.py::TestEddyViscosityRefusals",
                "tests/test_solver_transport.py::TestEddyViscosityPositivity",
                "tests/test_solver_transport.py::TestEddyViscosityNoneAndZero",
                "tests/test_solver_transport.py::TestEddyViscosityIsADiffusivity"
            );
        }
        subject system : CleanRoomSimulation;
        objective {
            verify t13;
            verify t01;
        }
    }

    verification def <'VC-N01'> VC_N01_StableStep {
        doc /*
         * The stable step is cfl_number over the sum of the directional rates in the worst cell, and a
         * step above it is refused.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = (
                "tests/test_solver_transport.py::TestStableDt",
                "tests/test_solver_transport.py::TestArgumentChecks::test_a_step_above_stable_dt_raises"
            );
        }
        subject system : CleanRoomSimulation;
        objective {
            verify n01;
        }
    }

    verification def <'VC-A06-I'> VC_A06_MonitorOnlyReads {
        doc /*
         * Architecture review: the monitor reads concentration fields and holds no reference it writes
         * through.
         */
        @VerifyMeta {
            method = VerificationMethod::Inspection;
            runsOn = RunsOn::review;
            records = (
                "docs/REVIEW_POLICY.md",
                "CLAUDE.md"
            );
        }
        subject system : CleanRoomSimulation;
        objective {
            verify a06;
        }
    }

    /* --- The foundation's requirements (prompt 116) --- */

    verification def <'VC-C01-I'> VC_C01_OneSource {
        doc /*
         * Architecture review: no simulation parameter is defined outside the configuration, and
         * the parts read each from it.
         */
        @VerifyMeta {
            method = VerificationMethod::Inspection;
            runsOn = RunsOn::review;
            records = (
                "docs/REVIEW_POLICY.md",
                "CLAUDE.md"
            );
        }
        subject system : CleanRoomSimulation;
        objective {
            verify c01;
        }
    }

    verification def <'VC-C02'> VC_C02_ValidatedAtLoad {
        doc /*
         * The loader's refusals at load: a missing section or key, a value of the wrong type, not
         * finite or out of range, each naming the key.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = (
                "tests/test_config.py::TestSimConfigMissingSections",
                "tests/test_config.py::TestSimConfigMissingKeys",
                "tests/test_config.py::TestSimConfigInvalidValues",
                "tests/test_config.py::TestFiniteNumbers"
            );
        }
        subject system : CleanRoomSimulation;
        objective {
            verify c02;
        }
    }

    verification def <'VC-C03'> VC_C03_ScenarioInheritance {
        doc /*
         * A scenario file over its base: its own sections merged over the base's, and the
         * reference scenarios extending the default room.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = (
                "tests/test_config.py::TestScenarioInheritance",
                "tests/test_config.py::test_the_reference_scenarios_extend_the_default_room"
            );
        }
        subject system : CleanRoomSimulation;
        objective {
            verify c03;
        }
    }

    verification def <'VC-C04-I'> VC_C04_ConstantsOnce {
        doc /*
         * Architecture review: each physical constant is defined in src/constants.py alone.
         */
        @VerifyMeta {
            method = VerificationMethod::Inspection;
            runsOn = RunsOn::review;
            records = (
                "docs/REVIEW_POLICY.md",
                "CLAUDE.md"
            );
        }
        subject system : CleanRoomSimulation;
        objective {
            verify c04;
        }
    }

    verification def <'VC-S07-I'> VC_S07_StaggeredArrangement {
        doc /*
         * Architecture review: pressure at the cell centres, u on the east-west faces and v on the
         * north-south faces.
         */
        @VerifyMeta {
            method = VerificationMethod::Inspection;
            runsOn = RunsOn::review;
            records = (
                "docs/REVIEW_POLICY.md",
                "CLAUDE.md"
            );
        }
        subject system : CleanRoomSimulation;
        objective {
            verify s07;
        }
    }

    verification def <'VAL-001'> VAL001_Poiseuille {
        doc /*
         * Poiseuille flow on the staggered solver: the L2 error below 1% on 80x40, uniform and
         * wall-clustered.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = "tests/test_poiseuille.py";
        }
        subject system : CleanRoomSimulation;
        objective {
            verify s07;
            verify s01;
            verify s02;
            verify s04;
            verify s08;
            verify s09;
            verify s12;
            verify s16;
            verify s18;
        }
    }

    verification def <'VAL-002'> VAL002_LidDrivenCavity {
        doc /*
         * The lid-driven cavity at Re 100 on the staggered solver against marchi_2009_re100: the
         * largest centreline error below 2% of the lid speed; CI runs the case file's 40x40.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = "tests/test_lid_cavity.py";
        }
        subject system : CleanRoomSimulation;
        objective {
            verify s07;
            verify s01;
            verify s03;
            verify s04;
            verify s08;
            verify s09;
            verify s16;
            verify s18;
        }
    }

    verification def <'VC-S11'> VC_S11_Stretching {
        doc /*
         * Each axis stretched by its ratio or its wall spacing, the other derived, symmetric and
         * closing on its length exactly, or clustered between breakpoints, and the loader reading
         * the mesh section.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = (
                "tests/test_mesh.py::TestGeometricClustering",
                "tests/test_mesh.py::TestInteriorClustering",
                "tests/test_config.py::TestMeshStretching",
                "tests/test_config.py::TestMeshBreakpoints"
            );
        }
        subject system : CleanRoomSimulation;
        objective {
            verify s11;
        }
    }

    verification def <'VC-S12.1'> VC_S12_1_SharedInterpretation {
        doc /*
         * The registry's coverage, conditions and lookup, and the velocity and concentration
         * layers agreeing on which faces are inlets.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = (
                "tests/test_boundary_registry.py",
                "tests/test_boundary_concentration.py::test_both_layers_agree_on_which_faces_are_inlets"
            );
        }
        subject system : CleanRoomSimulation;
        objective {
            verify s12_1;
        }
    }

    /* --- The obligations, one case each --- */

    verification def <'VC-T01-1'> VC_T01_1 {
        doc /*
         * The tests that pin OBL-T01-1.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = (
                "tests/test_solver_transport.py::TestArgumentChecks::test_the_input_field_is_not_modified_and_the_output_is_fresh",
                "tests/test_solver_transport.py::TestWithTheRealBoundaryLayer::test_solid_cells_are_zero_after_a_step_and_carry_no_flux"
            );
        }
        subject system : CleanRoomSimulation;
        objective {
            verify oblT01_1;
        }
    }

    verification def <'VC-T01-2'> VC_T01_2 {
        doc /*
         * The tests that pin OBL-T01-2.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = (
                "tests/test_solver_transport.py::TestAdvection::test_a_domain_face_behind_an_edge_obstacle_carries_no_flux",
                "tests/test_solver_transport.py::TestWithTheRealBoundaryLayer::test_solid_cells_are_zero_after_a_step_and_carry_no_flux",
                "tests/test_boundary_concentration.py::TestSolidEdgeCells"
            );
        }
        subject system : CleanRoomSimulation;
        objective {
            verify oblT01_2;
        }
    }

    verification def <'VC-T01-3'> VC_T01_3 {
        doc /*
         * The tests that pin OBL-T01-3.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = (
                "tests/test_solver_transport.py::TestAdvection::test_an_inlet_carries_its_concentration_and_the_budget_books_it",
                "tests/test_solver_transport.py::TestAdvection::test_an_outflow_face_carries_the_upwind_cell_and_the_budget_books_it",
                "tests/test_solver_transport.py::TestAdvection::test_the_inlet_value_is_the_far_node_of_the_first_interior_face",
                "tests/test_solver_transport.py::TestAdvection::test_a_far_node_inside_an_obstacle_reads_as_the_upstream_value"
            );
        }
        subject system : CleanRoomSimulation;
        objective {
            verify oblT01_3;
        }
    }

    verification def <'VC-T01-4'> VC_T01_4 {
        doc /*
         * The tests that pin OBL-T01-4.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = (
                "tests/test_diffusion.py",
                "tests/test_constancy.py"
            );
        }
        subject system : CleanRoomSimulation;
        objective {
            verify oblT01_4;
        }
    }

    verification def <'VC-T01-5'> VC_T01_5 {
        doc /*
         * The tests that pin OBL-T01-5.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = (
                "tests/test_solver_transport.py::TestConstruction::test_conditions_of_the_wrong_shape_are_refused",
                "tests/test_solver_transport.py::TestArgumentChecks::test_conditions_of_a_dtype_the_contract_does_not_name_are_refused",
                "tests/test_solver_transport.py::TestArgumentChecks::test_conditions_with_a_nan_or_a_negative_deposition_are_refused",
                "tests/test_boundary_concentration.py::TestSynthetic::test_every_array_has_the_documented_shape_dtype_and_is_read_only"
            );
        }
        subject system : CleanRoomSimulation;
        objective {
            verify oblT01_5;
        }
    }

    verification def <'VC-T03-1'> VC_T03_1 {
        doc /*
         * The tests that pin OBL-T03-1.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = "tests/test_solver_transport.py::TestSettlingAndDeposition";
        }
        subject system : CleanRoomSimulation;
        objective {
            verify oblT03_1;
            verify t03;
        }
    }

    verification def <'VC-T03-2'> VC_T03_2 {
        doc /*
         * The tests that pin OBL-T03-2.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = (
                "tests/test_boundary_concentration.py::TestSynthetic::test_settling_mask_is_the_air_between_and_the_openings_but_not_the_walls",
                "tests/test_boundary_concentration.py::TestProduct::test_floor_returns_carry_nothing_in_and_settle_out"
            );
        }
        subject system : CleanRoomSimulation;
        objective {
            verify oblT03_2;
        }
    }

    verification def <'VC-T05-1'> VC_T05_1 {
        doc /*
         * The tests that pin OBL-T05-1.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = (
                "tests/test_conservation_budget.py::TestSolverBudget::test_each_step_books_its_leftover_and_the_budget_closes",
                "tests/test_conservation_budget.py::TestMassBudgetLeftover",
                "tests/test_solver_transport.py::TestWithTheRealBoundaryLayer::test_the_budget_closes_with_everything_on_over_an_arbitrary_field"
            );
        }
        subject system : CleanRoomSimulation;
        objective {
            verify oblT05_1;
        }
    }

    verification def <'VC-T05-2'> VC_T05_2 {
        doc /*
         * The tests that pin OBL-T05-2.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = (
                "tests/test_conservation_budget.py::TestSolverBudget::test_each_step_s_leftover_is_within_its_share",
                "tests/test_conservation_budget.py::TestSolverBudget::test_the_share_made_the_solve_take_more_sweeps",
                "tests/test_conservation_budget.py::TestSolverBudget::test_the_first_release_step_gets_a_share_with_its_own_source_in_the_supply",
                "tests/test_time_integration.py::TestConservationBudget::test_every_steps_leftover_is_within_its_share_and_the_bound_holds"
            );
        }
        subject system : CleanRoomSimulation;
        objective {
            verify oblT05_2;
        }
    }

    verification def <'VC-T05-3'> VC_T05_3 {
        doc /*
         * The tests that pin OBL-T05-3.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = (
                "tests/test_conservation_budget.py::TestSolverBudget::test_the_refusal_fires_when_the_accumulated_leftover_reaches_the_limit",
                "tests/test_conservation_budget.py::TestSolverBudget::test_the_refusal_reads_the_supply_not_the_content",
                "tests/test_time_integration.py::TestConservationBudget::test_a_breach_exits_1_and_leaves_the_checkpoint"
            );
        }
        subject system : CleanRoomSimulation;
        objective {
            verify oblT05_3;
        }
    }

    verification def <'VC-T05-4'> VC_T05_4 {
        doc /*
         * The tests that pin OBL-T05-4.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = (
                "tests/test_conservation_budget.py::TestLeftover",
                "tests/test_conservation_budget.py::TestWithoutTheBound"
            );
        }
        subject system : CleanRoomSimulation;
        objective {
            verify oblT05_4;
        }
    }

    verification def <'VC-T05-5'> VC_T05_5 {
        doc /*
         * The tests that pin OBL-T05-5.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = (
                "tests/test_solver_transport.py::TestRestoreBudgets",
                "tests/test_conservation_budget.py::TestMassBudgetLeftover::test_a_restore_with_an_unknown_leftover_is_refused",
                "tests/test_time_integration.py::TestConservationBudget::test_a_restart_carries_the_accumulated_leftover",
                "tests/test_time_integration.py::TestConservationBudget::test_an_older_run_file_reads_and_its_restart_is_refused"
            );
        }
        subject system : CleanRoomSimulation;
        objective {
            verify oblT05_5;
        }
    }

    verification def <'VC-T05-6'> VC_T05_6 {
        doc /*
         * The tests that pin OBL-T05-6.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = (
                "tests/test_solver_transport.py::TestArgumentChecks::test_a_nan_face_velocity_is_refused_before_any_arithmetic",
                "tests/test_solver_transport.py::TestEddyViscosityRefusals::test_a_bad_field_is_refused_and_the_budget_untouched"
            );
        }
        subject system : CleanRoomSimulation;
        objective {
            verify oblT05_6;
        }
    }

    verification def <'VC-T05-7'> VC_T05_7 {
        doc /*
         * The tests that pin OBL-T05-7.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = (
                "tests/test_io_manager.py::TestFrames::test_what_is_written_is_what_is_read",
                "tests/test_io_manager.py::TestFrames::test_an_unknown_leftover_is_stored_and_read_back_as_unknown"
            );
        }
        subject system : CleanRoomSimulation;
        objective {
            verify oblT05_7;
        }
    }

    verification def <'VC-T09-1'> VC_T09_1 {
        doc /*
         * The tests that pin OBL-T09-1.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = (
                "tests/test_boundary_concentration.py::TestSynthetic::test_obstacle_and_edge_faces_take_the_surface_their_normal_gives",
                "tests/test_boundary_concentration.py::TestSynthetic::test_deposition_surface_override_reaches_exactly_the_overridden_faces",
                "tests/test_boundary_concentration.py::TestSynthetic::test_classes_differ_only_where_deposition_depends_on_the_class",
                "tests/test_solver_transport.py::TestWithTheRealBoundaryLayer::test_obstacle_faces_are_booked_as_obstacle_and_domain_faces_by_surface"
            );
        }
        subject system : CleanRoomSimulation;
        objective {
            verify oblT09_1;
        }
    }

    verification def <'VC-T09-2'> VC_T09_2 {
        doc /*
         * The tests that pin OBL-T09-2.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = (
                "tests/test_particles.py::TestParticlePhysicsUnit::test_all_settling_positive",
                "tests/test_particles.py::TestParticlePhysicsUnit::test_gravity_orders_the_three_orientations",
                "tests/test_particles.py::TestParticlePhysicsUnit::test_the_still_air_limits",
                "tests/test_solver_transport.py::TestSettlingAndDeposition::test_the_floor_removes_once_and_the_floor_row_is_stationary"
            );
        }
        subject system : CleanRoomSimulation;
        objective {
            verify oblT09_2;
        }
    }

    verification def <'VC-T10-1'> VC_T10_1 {
        doc /*
         * The tests that pin OBL-T10-1.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = (
                "tests/test_boundary_concentration.py::TestProduct::test_a_filtered_supply_carries_the_value_times_one_minus_its_efficiency",
                "tests/test_boundary_concentration.py::TestProduct::test_clean_supply_carries_nothing_in",
                "tests/test_boundary_concentration.py::TestSynthetic::test_inflow_is_zero_everywhere_with_no_concentration_key"
            );
        }
        subject system : CleanRoomSimulation;
        objective {
            verify oblT10_1;
        }
    }

    verification def <'VC-T12-1'> VC_T12_1 {
        doc /*
         * The tests that pin OBL-T12-1.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = (
                "tests/test_solver_transport.py::TestLimiter",
                "tests/test_scalar_scheme.py::TestUniformField"
            );
        }
        subject system : CleanRoomSimulation;
        objective {
            verify oblT12_1;
        }
    }

    verification def <'VC-T12-2'> VC_T12_2 {
        doc /*
         * The tests that pin OBL-T12-2.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = (
                "tests/test_scalar_scheme.py::TestPositivity",
                "tests/test_scalar_scheme.py::TestConjugateGradient::test_the_transport_solver_asks_for_jacobi",
                "tests/test_solver_transport.py::TestSettlingAndDeposition::test_the_deposition_sink_is_implicit_so_a_thin_cell_cannot_go_negative"
            );
        }
        subject system : CleanRoomSimulation;
        objective {
            verify oblT12_2;
            verify t12;
        }
    }

    verification def <'VC-N01-1'> VC_N01_1 {
        doc /*
         * The tests that pin OBL-N01-1.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = (
                "tests/test_time_integration.py::TestPlan",
                "tests/test_time_integration.py::TestDoor::test_every_interval_is_divided_and_every_switch_is_a_step"
            );
        }
        subject system : CleanRoomSimulation;
        objective {
            verify oblN01_1;
        }
    }

    verification def <'VC-A06-1'> VC_A06_1 {
        doc /*
         * The tests that pin OBL-A06-1.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = (
                "tests/test_alert_latency.py::TestScenarioRun::test_the_fields_are_read_only_and_unchanged_across_every_update",
                "tests/test_alert_latency.py::TestPlantedSeries::test_a_writeable_field_is_left_bitwise_as_it_was",
                "tests/test_monitor.py::TestArrivalTracker::test_update_leaves_a_writeable_field_bitwise_as_it_was"
            );
        }
        subject system : CleanRoomSimulation;
        objective {
            verify oblA06_1;
        }
    }

    verification def <'VC-S12.1-1'> VC_S12_1_1 {
        doc /*
         * The tests that pin OBL-S12.1-1.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = (
                "tests/test_boundary_concentration.py::test_both_layers_agree_on_which_faces_are_inlets",
                "tests/test_boundary_concentration.py::test_the_cavity_lid_is_a_ceiling_to_the_scalar_layer"
            );
        }
        subject system : CleanRoomSimulation;
        objective {
            verify oblS12_1_1;
        }
    }

    verification def <'VC-S15-1'> VC_S15_1 {
        doc /*
         * The tests that pin OBL-S15-1.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = (
                "tests/test_scalar_scheme.py::TestHeldCells",
                "tests/test_scalar_scheme.py::TestConjugateGradient::test_a_held_cell_keeps_its_value_exactly",
                "tests/test_scalar_scheme.py::TestConjugateGradient::test_the_cap_is_honoured_and_falls_back",
                "tests/test_scalar_scheme.py::TestConjugateGradient::test_a_negative_converged_cg_value_falls_back_to_jacobi_from_c_star",
                "tests/test_scalar_scheme.py::TestConjugateGradient::test_a_zero_converged_cg_value_falls_back_too"
            );
        }
        subject system : CleanRoomSimulation;
        objective {
            verify oblS15_1;
        }
    }

    verification def <'VC-S16-1'> VC_S16_1 {
        doc /*
         * The tests that pin OBL-S16-1.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = "tests/test_solver_transport.py::TestEddyViscosityNoneAndZero";
        }
        subject system : CleanRoomSimulation;
        objective {
            verify oblS16_1;
        }
    }

    verification def <'VC-A01-1'> VC_A01_1 {
        doc /*
         * The tests that pin OBL-A01-1.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = (
                "tests/test_alert_latency.py::TestPlantedSeries",
                "tests/test_monitor.py::TestUpdate"
            );
        }
        subject system : CleanRoomSimulation;
        objective {
            verify oblA01_1;
        }
    }

    verification def <'VC-A01-2'> VC_A01_2 {
        doc /*
         * The tests that pin OBL-A01-2.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = (
                "tests/test_monitor.py::TestUpdateFromReadings",
                "tests/test_monitor.py::TestUpdateFromChunk"
            );
        }
        subject system : CleanRoomSimulation;
        objective {
            verify oblA01_2;
        }
    }

    verification def <'VC-A02-1'> VC_A02_1 {
        doc /*
         * The tests that pin OBL-A02-1.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = (
                "tests/test_time_integration.py::TestSensorsAndInputs::test_a_sensor_on_a_face_reads_the_cell_below_and_left_of_it",
                "tests/test_time_integration.py::TestSensorsAndInputs::test_a_face_that_rounds_below_its_sensor_is_still_the_sensors_face",
                "tests/test_time_integration.py::TestSensorsAndInputs::test_a_sensor_in_a_solid_cell_is_refused",
                "tests/test_monitor.py::TestConstruction::test_each_sensor_reads_the_cell_of_sensor_cells"
            );
        }
        subject system : CleanRoomSimulation;
        objective {
            verify oblA02_1;
        }
    }

    verification def <'VC-A03-1'> VC_A03_1 {
        doc /*
         * The tests that pin OBL-A03-1.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = (
                "tests/test_cumulative_counting.py::TestChannels",
                "tests/test_cumulative_counting.py::TestMonitorOnTheSum",
                "tests/test_cumulative_counting.py::TestMapsAndRecoveryOnTheSum"
            );
        }
        subject system : CleanRoomSimulation;
        objective {
            verify oblA03_1;
        }
    }

    verification def <'VC-A03-2'> VC_A03_2 {
        doc /*
         * The tests that pin OBL-A03-2.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = (
                "tests/test_io_manager.py::TestCountingMarks",
                "tests/test_cumulative_counting.py::TestRecords",
                "tests/test_time_integration.py::TestArrivalMaps::test_a_per_class_checkpoint_refuses_the_restart"
            );
        }
        subject system : CleanRoomSimulation;
        objective {
            verify oblA03_2;
        }
    }

    verification def <'VC-A04-1'> VC_A04_1 {
        doc /*
         * The tests that pin OBL-A04-1.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = (
                "tests/test_monitor.py::TestLatencies",
                "tests/test_monitor.py::TestArrivalTracker::test_the_maps_and_the_monitor_agree_at_the_sensors_to_the_step",
                "tests/test_time_integration.py::TestArrivalMaps::test_the_sensors_latencies_from_the_map_equal_the_monitors"
            );
        }
        subject system : CleanRoomSimulation;
        objective {
            verify oblA04_1;
        }
    }

    verification def <'VC-A04-2'> VC_A04_2 {
        doc /*
         * The tests that pin OBL-A04-2.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = "tests/test_monitor.py::TestContaminatingEvents";
        }
        subject system : CleanRoomSimulation;
        objective {
            verify oblA04_2;
        }
    }

    verification def <'VC-A04-3'> VC_A04_3 {
        doc /*
         * The tests that pin OBL-A04-3.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = (
                "tests/test_time_integration.py::TestArrivalMaps::test_the_maps_are_the_rule_on_every_steps_fields",
                "tests/test_time_integration.py::TestArrivalMaps::test_a_restart_across_a_partly_filled_map_is_the_uninterrupted_run",
                "tests/test_time_integration.py::TestArrivalMaps::test_a_restart_rewrites_the_maps_from_its_checkpoint_at_once",
                "tests/test_time_integration.py::TestArrivalMaps::test_every_run_has_maps_and_no_sensors_no_latencies",
                "tests/test_monitor.py::TestArrivalTracker::test_a_restored_tracker_continues_bitwise"
            );
        }
        subject system : CleanRoomSimulation;
        objective {
            verify oblA04_3;
        }
    }

    verification def <'VC-V01-1'> VC_V01_1 {
        doc /*
         * The tests that pin OBL-V01-1.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = (
                "tests/test_solver_transport.py::TestFieldHistory",
                "tests/test_io_manager.py::TestFrames::test_what_is_written_is_what_is_read"
            );
        }
        subject system : CleanRoomSimulation;
        objective {
            verify oblV01_1;
        }
    }

    verification def <'VC-D14-1'> VC_D14_1 {
        doc /*
         * The tests that pin REQ-T15.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = (
                "tests/test_solver_transport.py::TestVents",
                "tests/test_solver_transport.py::test_the_budget_books_every_vent_orientation_in_and_out",
                "tests/test_solver_transport.py::TestVentConditionRefusals",
                "tests/test_solver_transport.py::TestStretchedRecirculation",
                "tests/test_boundary_concentration.py::TestVents",
                "tests/test_scalar_scheme.py::test_a_vent_face_carries_the_inflow_in_and_the_room_cell_out"
            );
        }
        subject system : CleanRoomSimulation;
        objective {
            verify t15;
        }
    }

    verification def <'VC-D14-2'> VC_D14_2 {
        doc /*
         * The tests that pin REQ-T16.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = (
                "tests/test_time_integration.py::TestDoor::test_the_hand_over_carries_the_fields_and_budgets_unchanged",
                "tests/test_time_integration.py::TestDoor::test_two_states_solved_the_second_warm_and_reused"
            );
        }
        subject system : CleanRoomSimulation;
        objective {
            verify t16;
        }
    }

    verification def <'VC-D14-3'> VC_D14_3 {
        doc /*
         * The tests that pin REQ-T17.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = (
                "tests/test_time_integration.py::TestTransportOnly::test_the_source_enters_the_source_slot_for_its_duration",
                "tests/test_solver_transport.py::TestSources"
            );
        }
        subject system : CleanRoomSimulation;
        objective {
            verify t17;
        }
    }

    verification def <'VC-D14-4'> VC_D14_4 {
        doc /*
         * The tests that pin REQ-T18.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = (
                "tests/test_time_integration.py::TestCleanOut::test_frames_and_budgets",
                "tests/test_time_integration.py::TestTransportOnly::test_end_to_end_on_the_kept_state",
                "tests/test_time_integration.py::TestTransportOnly::test_a_run_without_sensors_writes_its_frames_and_no_readings",
                "tests/test_alert_latency.py::TestScenarioRun::test_the_series_has_every_step_and_the_monitor_saw_each",
                "tests/test_io_manager.py::TestFrames::test_sensor_readings_are_appended_and_read_back"
            );
        }
        subject system : CleanRoomSimulation;
        objective {
            verify t18;
        }
    }

    verification def <'VC-D14-5'> VC_D14_5 {
        doc /*
         * The tests that pin REQ-T19.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = (
                "tests/test_time_integration.py::TestRestart",
                "tests/test_io_manager.py::TestMarchRestart",
                "tests/test_io_manager.py::TestCheckpoints::test_the_march_checkpoint_is_what_was_written"
            );
        }
        subject system : CleanRoomSimulation;
        objective {
            verify t19;
        }
    }

    verification def <'VC-D14-6'> VC_D14_6 {
        doc /*
         * The tests that pin REQ-T20.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = (
                "tests/test_io_manager.py::TestCrashSafety",
                "tests/test_io_manager.py::TestCheckpoints::test_the_two_checkpoints_keep_each_other"
            );
        }
        subject system : CleanRoomSimulation;
        objective {
            verify t20;
        }
    }

    verification def <'VC-D14-7'> VC_D14_7 {
        doc /*
         * The tests that pin REQ-T21.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = (
                "tests/test_io_manager.py::TestRestartRefusals",
                "tests/test_io_manager.py::TestRestartHash"
            );
        }
        subject system : CleanRoomSimulation;
        objective {
            verify t21;
        }
    }

    verification def <'VC-D14-8'> VC_D14_8 {
        doc /*
         * The tests that pin REQ-T22.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = (
                "tests/test_io_manager.py::TestFrames::test_discard_after_keeps_what_the_checkpoint_covers",
                "tests/test_io_manager.py::TestSweepCounts::test_discard_after_trims_the_counts_with_the_readings",
                "tests/test_io_manager.py::TestSweepCounts::test_discard_march_drops_the_counts",
                "tests/test_io_manager.py::TestAlerts::test_the_discards",
                "tests/test_io_manager.py::TestArrival::test_the_discards",
                "tests/test_io_manager.py::TestRecovery::test_discards_leave_it_alone"
            );
        }
        subject system : CleanRoomSimulation;
        objective {
            verify t22;
        }
    }

    verification def <'VC-D14-9'> VC_D14_9 {
        doc /*
         * The tests that pin REQ-T23.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = (
                "tests/test_time_integration.py::TestRecoveryTracker",
                "tests/test_time_integration.py::TestCleanOut",
                "tests/test_io_manager.py::TestRecovery"
            );
        }
        subject system : CleanRoomSimulation;
        objective {
            verify t23;
        }
    }

    verification def <'VC-D15-1'> VC_D15_1 {
        doc /*
         * The tests that pin REQ-A08.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = (
                "tests/test_alert_latency.py::TestScenarioRun::test_the_stored_readings_are_the_frames_cell_values",
                "tests/test_alert_latency.py::TestScenarioRun::test_the_alert_table_is_the_one_the_sensor_series_implies",
                "tests/test_alert_latency.py::TestRestart",
                "tests/test_monitor.py::TestState",
                "tests/test_io_manager.py::TestAlerts"
            );
        }
        subject system : CleanRoomSimulation;
        objective {
            verify a08;
        }
    }

    verification def <'VC-D18-1'> VC_D18_1 {
        doc /*
         * The tests that pin REQ-T24.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = (
                "tests/test_io_manager.py::TestSweepCounts",
                "tests/test_time_integration.py::TestSweepCounts"
            );
        }
        subject system : CleanRoomSimulation;
        objective {
            verify t24;
        }
    }

    /* --- The foundation's obligations (prompt 116) --- */

    verification def <'VC-C01-1'> VC_C01_1 {
        doc /*
         * The tests that pin OBL-C01-1.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = (
                "tests/test_config.py::TestPressureKeys::test_solver_keys_is_the_one_ordered_list",
                "tests/test_config.py::TestMomentumSweepsKey::test_it_is_a_solver_key_after_the_required_ones",
                "tests/test_config.py::TestCheckpointIntervalKey::test_it_is_the_last_solver_key",
                "tests/test_benchmark.py::test_every_solver_key_is_recorded_from_the_one_list"
            );
        }
        subject system : CleanRoomSimulation;
        objective {
            verify oblC01_1;
        }
    }

    verification def <'VC-C01-2'> VC_C01_2 {
        doc /*
         * Architecture review: a change of a configuration field reaches every part that reads it.
         */
        @VerifyMeta {
            method = VerificationMethod::Inspection;
            runsOn = RunsOn::review;
            records = (
                "docs/REVIEW_POLICY.md",
                "CLAUDE.md"
            );
        }
        subject system : CleanRoomSimulation;
        objective {
            verify oblC01_2;
        }
    }

    verification def <'VC-C01-3'> VC_C01_3 {
        doc /*
         * Architecture review: a key's choices and bounds are the configuration module's
         * constants, imported where they are read.
         */
        @VerifyMeta {
            method = VerificationMethod::Inspection;
            runsOn = RunsOn::review;
            records = (
                "docs/REVIEW_POLICY.md",
                "CLAUDE.md"
            );
        }
        subject system : CleanRoomSimulation;
        objective {
            verify oblC01_3;
        }
    }

    verification def <'VC-C01-4'> VC_C01_4 {
        doc /*
         * The tests that pin OBL-C01-4.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = "tests/test_config.py::TestMergedMapping";
        }
        subject system : CleanRoomSimulation;
        objective {
            verify oblC01_4;
        }
    }

    verification def <'VC-C02-1'> VC_C02_1 {
        doc /*
         * The tests that pin OBL-C02-1.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = (
                "tests/test_config.py::TestStoppingRuleKeys::test_an_unknown_solver_key_is_rejected",
                "tests/test_config.py::TestPressureKeys::test_the_retired_pressure_tol_is_refused_naming_the_new_key",
                "tests/test_config.py::TestTransportSection::test_unknown_key_and_non_mapping_are_rejected",
                "tests/test_config.py::TestTurbulenceSection::test_unknown_key_and_non_mapping_are_rejected",
                "tests/test_config.py::TestSegmentRules::test_an_unknown_segment_key_raises_naming_the_segment",
                "tests/test_config.py::TestMeshStretching::test_unknown_axis_or_key_raises",
                "tests/test_config.py::TestScenarioInheritance::test_an_unknown_scenario_key_is_refused",
                "tests/test_config.py::TestScenarioEvents::test_an_unknown_event_key_is_refused",
                "tests/test_config.py::TestTransientSection::test_a_bad_key_is_refused",
                "tests/test_config.py::TestVents::test_an_unknown_key_on_a_vent_is_refused",
                "tests/test_config.py::TestPlacementSection::test_a_bad_section_is_refused_by_name",
                "tests/test_config.py::TestUnknownKeysInEverySection"
            );
        }
        subject system : CleanRoomSimulation;
        objective {
            verify oblC02_1;
        }
    }

    verification def <'VC-C02-2'> VC_C02_2 {
        doc /*
         * The tests that pin OBL-C02-2.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = (
                "tests/test_config.py::TestSimConfigMissingSections",
                "tests/test_config.py::TestSimConfigMissingKeys",
                "tests/test_config.py::TestSimConfigInvalidValues",
                "tests/test_config.py::TestFiniteNumbers",
                "tests/test_config.py::TestSectionShapeGuards",
                "tests/test_config.py::TestObstacleBoundsInY",
                "tests/test_config.py::TestFromDict::test_validates_like_the_file_constructor"
            );
        }
        subject system : CleanRoomSimulation;
        objective {
            verify oblC02_2;
        }
    }

    verification def <'VC-C02-3'> VC_C02_3 {
        doc /*
         * The tests that pin OBL-C02-3.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = (
                "tests/test_config.py::TestSegmentKeys",
                "tests/test_config.py::TestSegmentRules"
            );
        }
        subject system : CleanRoomSimulation;
        objective {
            verify oblC02_3;
        }
    }

    verification def <'VC-C02-4'> VC_C02_4 {
        doc /*
         * The tests that pin OBL-C02-4.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = (
                "tests/test_fixed_flow_outlet.py::TestConfiguration",
                "tests/test_config.py::TestBalanceWithComponentInlets",
                "tests/test_config.py::TestVents::test_a_closed_box_of_equal_stated_flows_loads_and_an_unequal_one_is_refused"
            );
        }
        subject system : CleanRoomSimulation;
        objective {
            verify oblC02_4;
        }
    }

    verification def <'VC-C02-5'> VC_C02_5 {
        doc /*
         * The tests that pin OBL-C02-5.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = "tests/test_config.py::TestVents";
        }
        subject system : CleanRoomSimulation;
        objective {
            verify oblC02_5;
        }
    }

    verification def <'VC-C02-6'> VC_C02_6 {
        doc /*
         * The tests that pin OBL-C02-6.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = (
                "tests/test_config.py::TestMeshStretching",
                "tests/test_config.py::TestMeshBreakpoints",
                "tests/test_config.py::TestMeshSectionFallbacks",
                "tests/test_config.py::TestSegmentWidths"
            );
        }
        subject system : CleanRoomSimulation;
        objective {
            verify oblC02_6;
        }
    }

    verification def <'VC-C02-7'> VC_C02_7 {
        doc /*
         * The tests that pin OBL-C02-7.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = (
                "tests/test_config.py::TestPressureKeys",
                "tests/test_config.py::TestStoppingRuleKeys",
                "tests/test_config.py::TestMomentumSweepsKey",
                "tests/test_config.py::TestCheckpointIntervalKey"
            );
        }
        subject system : CleanRoomSimulation;
        objective {
            verify oblC02_7;
        }
    }

    verification def <'VC-C02-8'> VC_C02_8 {
        doc /*
         * The tests that pin OBL-C02-8.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = "tests/test_config.py::TestTransportSection";
        }
        subject system : CleanRoomSimulation;
        objective {
            verify oblC02_8;
        }
    }

    verification def <'VC-C02-9'> VC_C02_9 {
        doc /*
         * The tests that pin OBL-C02-9.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = (
                "tests/test_config.py::TestTurbulenceSection",
                "tests/test_config.py::TestInletTurbulenceKeys"
            );
        }
        subject system : CleanRoomSimulation;
        objective {
            verify oblC02_9;
        }
    }

    verification def <'VC-C02-10'> VC_C02_10 {
        doc /*
         * The tests that pin OBL-C02-10.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = "tests/test_config.py::TestTransientSection";
        }
        subject system : CleanRoomSimulation;
        objective {
            verify oblC02_10;
        }
    }

    verification def <'VC-C02-11'> VC_C02_11 {
        doc /*
         * The tests that pin OBL-C02-11.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = (
                "tests/test_config.py::TestScenarioIntervalsLoad",
                "tests/test_config.py::TestScenarioEvents",
                "tests/test_config.py::TestScenarioReplace",
                "tests/test_config.py::TestScenarioSet",
                "tests/test_config.py::TestScenarioSource",
                "tests/test_config.py::TestScenarioInitial",
                "tests/test_config.py::TestScenarioHoldTime"
            );
        }
        subject system : CleanRoomSimulation;
        objective {
            verify oblC02_11;
        }
    }

    verification def <'VC-C02-12'> VC_C02_12 {
        doc /*
         * The tests that pin OBL-C02-12.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = (
                "tests/test_monitor.py::TestIsoClass",
                "tests/test_config.py::TestClassThresholdsKeys"
            );
        }
        subject system : CleanRoomSimulation;
        objective {
            verify oblC02_12;
        }
    }

    verification def <'VC-C02-13'> VC_C02_13 {
        doc /*
         * The tests that pin OBL-C02-13.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = "tests/test_config.py::TestPlacementSection";
        }
        subject system : CleanRoomSimulation;
        objective {
            verify oblC02_13;
        }
    }

    verification def <'VC-C02-14'> VC_C02_14 {
        doc /*
         * The tests that pin OBL-C02-14. The class TestBackendKey is named test by test: its
         * test_core_is_read_where_its_module_imports needs the compiled module and skips in
         * CI, and the rule is pinned without it by test_core_loads_where_its_module_does_not_import
         * (the module hidden, so it runs where the core is built as well).
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = (
                "tests/test_config.py::TestBackendKey::test_absent_is_the_reference_and_reference_is_read",
                "tests/test_config.py::TestBackendKey::test_another_value_is_refused",
                "tests/test_config.py::TestBackendKey::test_core_loads_where_its_module_does_not_import",
                "tests/test_config.py::TestBackendKey::test_core_is_refused_where_it_is_built_and_its_module_does_not_import",
                "tests/test_config.py::TestBackendKey::test_core_is_refused_with_a_transient_section",
                "tests/test_config.py::TestBackendKey::test_a_case_copy_names_its_backend_and_is_checked",
                "tests/test_config.py::TestBackendKey::test_a_copy_writes_its_backend_into_its_mapping",
                "tests/test_config.py::TestBackendKey::test_a_scenario_copy_names_its_backend_in_every_interval",
                "tests/test_config.py::TestCudaBackend"
            );
        }
        subject system : CleanRoomSimulation;
        objective {
            verify oblC02_14;
        }
    }

    verification def <'VC-C03-1'> VC_C03_1 {
        doc /*
         * The tests that pin OBL-C03-1.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = (
                "tests/test_config.py::TestScenarioInheritance",
                "tests/test_config.py::test_the_reference_scenarios_extend_the_default_room"
            );
        }
        subject system : CleanRoomSimulation;
        objective {
            verify oblC03_1;
        }
    }

    verification def <'VC-C03-2'> VC_C03_2 {
        doc /*
         * The tests that pin OBL-C03-2.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = (
                "tests/test_config.py::TestScenarioEvents::test_back_to_back_events_meet_whatever_the_rounding",
                "tests/test_config.py::TestScenarioEvents::test_events_on_two_segments_leave_no_sliver_interval",
                "tests/test_config.py::TestScenarioEvents::test_an_end_within_the_tolerance_of_t_end_loads",
                "tests/test_config.py::TestScenarioEvents::test_two_times_within_one_part_in_a_billion_of_t_end_are_one_instant",
                "tests/test_config.py::TestScenarioReplace::test_the_replacements_take_the_segments_place",
                "tests/test_config.py::TestScenarioReplace::test_an_empty_replacement_removes_the_segment",
                "tests/test_config.py::TestScenarioSet::test_the_keys_merge_over_the_segments",
                "tests/test_scenarios.py::TestIntervals::test_activation_at_the_start_and_expiry_at_the_end",
                "tests/test_scenarios.py::TestIntervals::test_the_intervals_cover_the_run_without_gaps"
            );
        }
        subject system : CleanRoomSimulation;
        objective {
            verify oblC03_2;
        }
    }

    verification def <'VC-C04-1'> VC_C04_1 {
        doc /*
         * Architecture review: each physical constant is defined in src/constants.py alone.
         */
        @VerifyMeta {
            method = VerificationMethod::Inspection;
            runsOn = RunsOn::review;
            records = (
                "docs/REVIEW_POLICY.md",
                "CLAUDE.md"
            );
        }
        subject system : CleanRoomSimulation;
        objective {
            verify oblC04_1;
        }
    }

    verification def <'VC-S07-1'> VC_S07_1 {
        doc /*
         * The tests that pin OBL-S07-1.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = "tests/test_staggered.py::TestShapesAndAllocation";
        }
        subject system : CleanRoomSimulation;
        objective {
            verify oblS07_1;
        }
    }

    verification def <'VC-S07-2'> VC_S07_2 {
        doc /*
         * The tests that pin OBL-S07-2.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = "tests/test_staggered.py::TestFaceToCenterAveraging";
        }
        subject system : CleanRoomSimulation;
        objective {
            verify oblS07_2;
        }
    }

    verification def <'VC-S11-1'> VC_S11_1 {
        doc /*
         * The tests that pin OBL-S11-1.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = (
                "tests/test_mesh.py::TestMeshGeometry",
                "tests/test_mesh.py::TestGeometricClustering::test_closes_on_the_domain_length_exactly",
                "tests/test_mesh.py::TestGeometricClustering::test_centers_are_face_midpoints",
                "tests/test_mesh.py::TestGeometricClustering::test_face_distances_convention",
                "tests/test_mesh.py::TestInteriorClustering::test_centres_are_midpoints_and_the_stencil_lengths_follow"
            );
        }
        subject system : CleanRoomSimulation;
        objective {
            verify oblS11_1;
        }
    }

    verification def <'VC-S11-2'> VC_S11_2 {
        doc /*
         * The tests that pin OBL-S11-2.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = (
                "tests/test_mesh.py::TestUniformArraysArePreserved",
                "tests/test_mesh.py::TestGeometricClustering",
                "tests/test_mesh.py::TestWallSpacingRefusals",
                "tests/test_mesh.py::TestInteriorClustering"
            );
        }
        subject system : CleanRoomSimulation;
        objective {
            verify oblS11_2;
        }
    }

    verification def <'VC-S12.1-2'> VC_S12_1_2 {
        doc /*
         * The tests that pin OBL-S12.1-2.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = (
                "tests/test_boundary_registry.py::TestCoverage",
                "tests/test_boundary_registry.py::TestRegistryLookup",
                "tests/test_boundary_registry.py::TestCoverageAlong"
            );
        }
        subject system : CleanRoomSimulation;
        objective {
            verify oblS12_1_2;
        }
    }

    verification def <'VC-S12.1-3'> VC_S12_1_3 {
        doc /*
         * The tests that pin OBL-S12.1-3.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = (
                "tests/test_boundary_registry.py::TestConditionOf",
                "tests/test_fixed_flow_outlet.py::TestRegistryCondition"
            );
        }
        subject system : CleanRoomSimulation;
        objective {
            verify oblS12_1_3;
        }
    }

    verification def <'VC-S12.1-4'> VC_S12_1_4 {
        doc /*
         * The tests that pin OBL-S12.1-4.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = (
                "tests/test_staggered.py::TestEdgeCells",
                "tests/test_staggered.py::TestObstacleFaceInputs",
                "tests/test_boundary_staggered.py::TestVents::test_the_box_faces_are_the_faces_between_its_cells_and_the_room"
            );
        }
        subject system : CleanRoomSimulation;
        objective {
            verify oblS12_1_4;
        }
    }

    verification def <'VC-S12.1-5'> VC_S12_1_5 {
        doc /*
         * The tests that pin OBL-S12.1-5.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = (
                "tests/test_boundary_registry.py::TestObstacleFaces",
                "tests/test_boundary_staggered.py::TestVents::test_the_first_vent_in_configuration_order_takes_a_shared_point",
                "tests/test_boundary_staggered.py::TestVentOrientations::test_each_vent_writes_its_velocity_with_the_sign_its_face_gives"
            );
        }
        subject system : CleanRoomSimulation;
        objective {
            verify oblS12_1_5;
        }
    }

    verification def <'VC-S12.1-6'> VC_S12_1_6 {
        doc /*
         * The tests that pin OBL-S12.1-6.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = (
                "tests/test_mesh.py::TestCellClassification",
                "tests/test_mesh.py::TestInteriorClustering::test_an_obstacle_on_breakpoints_takes_exactly_its_cells"
            );
        }
        subject system : CleanRoomSimulation;
        objective {
            verify oblS12_1_6;
        }
    }

    verification def <'VC-S13-1'> VC_S13_1 {
        doc /*
         * The tests that pin OBL-S13-1.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = "tests/test_staggered.py::TestFaceVelocities";
        }
        subject system : CleanRoomSimulation;
        objective {
            verify oblS13_1;
        }
    }

    /* --- The decision tools (prompt 112) --- */

    verification def <'VC-D01'> VC_D01_ReleaseBatch {
        doc /*
         * The batch on 80x30: the zero background and its refusal, the lattice's exclusions,
         * linearity at two release sizes, a spot equal to a direct run of the same release, the
         * resume after a kill between and during spots, and the batch file against the release
         * record's contract.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = (
                "tests/test_release_batch.py::TestTheRoom",
                "tests/test_release_batch.py::TestTheStop",
                "tests/test_release_batch.py::TestTheRuns",
                "tests/test_release_batch.py::TestTheRecordContract"
            );
        }
        subject system : CleanRoomSimulation;
        objective {
            verify d01;
        }
    }

    verification def <'VC-D01-I'> VC_D01_RecordContract {
        doc /*
         * The release record's contract in the model (CFD_Interfaces::ReleaseRecord), read by the
         * reviewer in its generated form; prompt 113's page reads it.
         */
        @VerifyMeta {
            method = VerificationMethod::Inspection;
            runsOn = RunsOn::review;
            records = "System-model/generated/RECORDS.json";
        }
        subject system : CleanRoomSimulation;
        objective {
            verify d01;
        }
    }

    verification def <'VC-D02'> VC_D02_Detection {
        doc /*
         * Detection at, just below and just above the floor; the default floor's arithmetic; the
         * first time a level is reached against the frames scanned, and between levels against the
         * stated interpolation.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = "tests/test_decision_reference.py::TestDetection";
        }
        subject system : CleanRoomSimulation;
        objective {
            verify d02;
        }
    }

    verification def <'VC-D03'> VC_D03_Coverage {
        doc /*
         * Coverage with weights and a budget against an independent count on synthetic records and
         * on the 80x30 batch.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = (
                "tests/test_decision_reference.py::TestCoverage",
                "tests/test_release_batch.py::TestTheReferenceOnTheBatch"
            );
        }
        subject system : CleanRoomSimulation;
        objective {
            verify d03;
        }
    }

    verification def <'VC-D04'> VC_D04_Placement {
        doc /*
         * The greedy against every addition scored by brute force, and its tie to the lowest index;
         * the candidate rules of configs/decision/page.yaml (prompt 120, AUD-09: below a height on
         * any surface, stands over a floor return, a door's leaf, a gap too narrow to reach; prompt
         * 121: stands near a door; prompt 124: a machine's vent), each
         * read from the one configuration, each geometric rule against a computation of its own on
         * the product room with its plant, and the page and the reference leaving out the same
         * points.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = (
                "tests/test_decision_reference.py::TestPlacement",
                "tests/test_decision_reference.py::TestTheCandidateRule",
                "tests/test_decision_reference.py::TestTheRulesConfiguration",
                "tests/test_release_batch.py::TestTheCandidateRules",
                "tests/test_release_batch.py::TestTheCandidateRulesPlants",
                "tests/test_decision_page.py::TestTheCandidateRules"
            );
        }
        subject system : CleanRoomSimulation;
        objective {
            verify d04;
        }
    }

    verification def <'VC-D04-F'> VC_D04_FailedRoom {
        doc /*
         * A layout reported beside others in a room after two failures (prompt 124): the failed
         * room's configuration is the designed one after those failures alone, its batch the
         * default's in its own room, its records judged with the designed room's places, a layout
         * carried from one room to the other by position, and the report's tables and scored
         * predictions the committed numbers.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = (
                "tests/test_failed_room.py::TestTheReport",
                "tests/test_failed_room.py::TestTheGaps",
                "tests/test_failed_room.py::test_the_failed_room_holds_every_recorded_point_of_the_designed",
                "tests/test_site_figures.py::TestTheReaderOfARoom",
                "tests/test_site_figures.py::TestCarried",
                "tests/test_config.py::test_the_failed_room_is_the_vents_file_after_two_failures",
                "tests/test_release_batch.py::TestTheRoom::test_a_venting_rooms_batch_is_the_defaults_in_its_own_room"
            );
        }
        subject system : CleanRoomSimulation;
        objective {
            verify d04;
        }
    }

    verification def <'VC-D04-P'> VC_D04_FailedRoomRecords {
        doc /*
         * The failed room's committed numbers regenerated from the batch files, on the machine of
         * record, which holds them.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::machineOfRecord;
            tests = "tests/test_failed_room.py::test_the_numbers_are_the_batches";
            records = "docs/reports/failed_room.md";
        }
        subject system : CleanRoomSimulation;
        objective {
            verify d04;
        }
    }

    verification def <'VC-D05'> VC_D05_Backtracking {
        doc /*
         * A known release recovered in the consistent set, the set against a search over release
         * times, and the plant that ignores the silent sensors; no release time after the first
         * detection, the silent sensors judged over the window watched, the best time clamped into
         * the interval reported with it, and releases of sizes off the ladder against the same
         * search (prompt 120, AUD-01), each with its plant.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = (
                "tests/test_decision_reference.py::TestBacktracking",
                "tests/test_decision_reference.py::TestCausality",
                "tests/test_decision_reference.py::TestTheWindow"
            );
        }
        subject system : CleanRoomSimulation;
        objective {
            verify d05;
        }
    }

    verification def <'VC-D06'> VC_D06_CleanTime {
        doc /*
         * The clean time against an independent scan of a stored room maximum series, with the hold:
         * clean from the first frame after the last one dirty, the batch's stop and the reference
         * agreeing on it on the 80x30 batch; and the median the page states, the two middle values
         * meaned on an even count (prompt 120, AUD-02).
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = (
                "tests/test_decision_reference.py::TestCleanTime",
                "tests/test_decision_reference.py::TestTheMedian",
                "tests/test_release_batch.py::TestTheReferenceOnTheBatch::test_the_batch_and_the_reference_hold_one_clean_boundary"
            );
        }
        subject system : CleanRoomSimulation;
        objective {
            verify d06;
        }
    }

    verification def <'VC-D07'> VC_D07_Page {
        doc /*
         * The page's parity with the reference in Node: every answer of a fixed set of states equal
         * within 1e-9 absolute and 1e-12 relative on the 80x30 trial's data, time budgets taken
         * from the records among them, each of the plants in the page (a weight dropped, the
         * silent sensors ignored, the hold ignored, a level one rung off, the budget ignored in
         * coverage and in greedy; prompt 120: causality dropped, the window ignored, the release
         * time not clamped, the clean time from the last frame dirty, the lower middle value as
         * the median) and one in the converter failing; and no network address in the page's
         * files. The product's data, the same states, is recorded in docs/reports/probe113.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = (
                "tests/test_decision_page.py::TestParity",
                "tests/test_decision_page.py::TestNoNetwork"
            );
        }
        subject system : CleanRoomSimulation;
        objective {
            verify d07;
        }
    }

    verification def <'VC-D08'> VC_D08_Rooms {
        doc /*
         * Waiting on a second room (Alex, 2026-12-16): the adapted room is parked until 3D
         * (docs/reports/phase7_adapted_room.md), and the page's switcher and comparison return
         * with a second room. When they do: two rooms' records read by the reference and the
         * page, each room's comparison measures equal to the reference's within VC-D07's
         * tolerance with a plant in the comparison failing, and the page naming each room's
         * class beside its answers.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            pendingOn = "a second room (Phase 8, in 3D)";
        }
        subject system : CleanRoomSimulation;
        objective {
            verify d08;
        }
    }

    verification def <'VC-D09'> VC_D09_PlannedFailures {
        doc /*
         * One layout over many room states (prompt 126): on small rooms, the dust released in the
         * air or gone by an outlet or a surface, a fan returning what it draws, the march's readings
         * those of its equations solved directly, a flow its rule did not stop refused, a state
         * without one named and given no share, and the choice of two places the best of every pair;
         * and the committed report, its tables the numbers, the gate held in the three rooms and
         * failed by the coarse grid, every estimate labelled one, and the held-back predictions as
         * committed.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = (
                "tests/test_quick_estimate.py::TestTheMatrix",
                "tests/test_quick_estimate.py::TestTheMarch",
                "tests/test_quick_estimate.py::TestWhatIsReadFromTheBatch",
                "tests/test_quick_estimate.py::TestTheRefusal",
                "tests/test_quick_estimate.py::TestTheStates",
                "tests/test_quick_estimate.py::TestTheChoice",
                "tests/test_quick_estimate.py::TestTheGate",
                "tests/test_quick_estimate.py::TestTheScript",
                "tests/test_planned_failures.py::TestTheReport",
                "tests/test_planned_failures.py::TestTheGateOnRecord",
                "tests/test_planned_failures.py::TestTheTables"
            );
        }
        subject system : CleanRoomSimulation;
        objective {
            verify d09;
        }
    }

    verification def <'VC-D09-P'> VC_D09_PlannedFailuresRecords {
        doc /*
         * The report's numbers regenerated from the states' estimates and the three full batches, on
         * the machine of record, which holds them.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::machineOfRecord;
            tests = "tests/test_planned_failures.py::test_the_numbers_are_the_records";
            records = "docs/reports/planned_failures.md";
        }
        subject system : CleanRoomSimulation;
        objective {
            verify d09;
        }
    }

    verification def <'VC-V04'> VC_V04_ConvergenceOnRecord {
        doc /*
         * Built by the flow slice (prompt 117): the convergence record written with a flow state
         * and read back bitwise, an older file read as convergence not recorded, a record one
         * iteration short refused writing and reading; on 80x30 the reference's record read back
         * equal to the solver's own series, its stopping rule's readings the values the rule
         * stopped on; and (prompt 118) the cavity's laminar solve under velocity_step, its residual
         * series and the residual it stopped on read back. Prompt 120 (AUD-14): a state read for a
         * march, from a kept file or the run file a restart continues, refused unless its rule
         * stopped it at the rule's current version, an explicit flag the only way past, recorded in
         * the run file; the batch file naming its flow's stop, count, version and hash and the
         * page's data refused without them; the plots of a field its rule did not stop labelled
         * so. The reference backend's test evidence, run in CI's test job.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = (
                "tests/test_io_manager.py::TestConvergenceRecord",
                "tests/test_time_integration.py::TestConvergenceOnRecord",
                "tests/test_io_manager.py::TestTheStopRequired",
                "tests/test_time_integration.py::TestAStateTheRuleDidNotStopIsRefused",
                "tests/test_decision_page.py::TestTheFlowOnRecord::test_the_batch_names_the_flow_its_runs_read",
                "tests/test_decision_page.py::TestTheFlowOnRecord::test_records_without_a_converged_flow_are_refused",
                "tests/test_view_field.py::test_a_field_its_rule_did_not_stop_is_labelled",
                "tests/test_self_convergence.py::test_the_map_of_an_unconverged_solve_says_so"
            );
        }
        subject system : CleanRoomSimulation;
        objective {
            verify v04;
        }
    }

    verification def <'VC-V04-M'> VC_V04_CoreAndDevice {
        doc /*
         * The same on the CPU core, the second CPU backend's test evidence: the core's record
         * against its solve under error_estimate (the dust scenario on 80x30) and under
         * velocity_step (the cavity on 16x16). The tests skip without the compiled core, as in
         * CI's test job, whose results the reconciliation reads; CI's core job runs them as
         * parity tests (prompt 118), and the machine of record's run of them is in the records:
         * slice 2's report for the dust scenario's, and the clean run of prompt 118's plants for
         * both.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::machineOfRecord;
            tests = "tests/test_time_integration.py::TestConvergenceOnRecordOnTheCore";
            records = (
                "docs/reports/model_slice_flow.md",
                "docs/reports/probe118/records/plants_a_core.json"
            );
        }
        subject system : CleanRoomSimulation;
        objective {
            verify v04;
        }
    }

    verification def <'VC-V04-D'> VC_V04_DeviceRunOfRecord {
        doc /*
         * The demonstration on the device (prompt 117): the dust scenario's flow state on 80x30
         * solved on the device, alone and under the device's lock, on the machine of record, its
         * record read back from the run file and compared with the solve's own, the three series
         * bitwise. Its report is docs/reports/model_slice_flow.md. The run file records the commit
         * as unknown: the run started at 10:07:56 local time on 2026-12-17, from a scratch tree
         * outside git, and commit 11685aa is dated 10:16:38; compared afterwards (prompt 118), the
         * tree's sources equal that commit's. A demonstration is settled at review: the reviewer
         * reads the run's record against its report.
         */
        @VerifyMeta {
            method = VerificationMethod::Demonstration;
            runsOn = RunsOn::review;
            records = (
                "docs/reports/model_slice_flow.md",
                "docs/reports/probe117/records/device_v04.json",
                "docs/reports/probe118/records/device_commit.json"
            );
        }
        subject system : CleanRoomSimulation;
        objective {
            verify v04;
        }
    }

    verification def <'VC-U01'> VC_U01_Reader {
        doc /*
         * Each answer's sentence read against the reference's value for the page's default state, by
         * a reader who did not build the page: the sentences as a browser showed them, and the
         * screenshot of the default state.
         */
        @VerifyMeta {
            method = VerificationMethod::Inspection;
            runsOn = RunsOn::review;
            records = (
                "docs/reports/probe113/records/browser_file.json",
                "docs/reports/probe113/default_state.png"
            );
        }
        subject system : CleanRoomSimulation;
        objective {
            verify u01;
        }
    }

    verification def <'VC-U01-T'> VC_U01_VisitorTrial {
        doc /*
         * What someone who has never seen the project finds on the page (prompt 123): the answers
         * before the map that supports them, the equipment named as in the videos, the identifiers
         * kept to the technical details; a share said to be of simulated releases in every current
         * text; the counts and shares of the website's figures on small records by hand; and a
         * room's data file unpacking to the records, the velocities and the plume it was packed
         * from (prompt 126). The 80x30 trial's runs ([trial]), in CI.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = (
                "tests/test_decision_page.py::TestAVisitorsPage[trial]",
                "tests/test_decision_page.py::TestTheWording",
                "tests/test_site_figures.py::TestTheParts",
                "tests/test_site_data.py::TestTheRecordsFields",
                "tests/test_site_data.py::TestTheFlowsFields",
                "tests/test_site_data.py::TestTheDrawing",
                "tests/test_site_data.py::test_the_check_refuses_a_file_that_differs"
            );
        }
        subject system : CleanRoomSimulation;
        objective {
            verify u01;
        }
    }

    verification def <'VC-U01-P'> VC_U01_VisitorProduct {
        doc /*
         * The same page on the product's records, and the committed figures of the website against
         * the round's tables and their own regeneration, and each room's data file unpacked to its
         * records and run, on the machine of record, which holds the records and the run files.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::machineOfRecord;
            tests = (
                "tests/test_decision_page.py::TestAVisitorsPage[product]",
                "tests/test_site_figures.py::TestTheCommittedFigures",
                "tests/test_site_data.py::test_a_rooms_file_unpacks_to_its_records_and_run"
            );
            records = "docs/reports/phase7_site_assets.md";
        }
        subject system : CleanRoomSimulation;
        objective {
            verify u01;
        }
    }

    verification def <'VC-U02'> VC_U02_Assumptions {
        doc /*
         * Every input that sets an answer shown beside the answers with its value, its default and
         * the default's source, in the screenshot of the default state.
         */
        @VerifyMeta {
            method = VerificationMethod::Inspection;
            runsOn = RunsOn::review;
            records = "docs/reports/probe113/default_state.png";
        }
        subject system : CleanRoomSimulation;
        objective {
            verify u02;
        }
    }

    verification def <'VC-U02-T'> VC_U02_StripTrial {
        doc /*
         * The strip of assumptions and the three short limits shown when the page loads, with
         * nothing opened, and every setting moved off its default shown beside that default
         * (prompt 123). The 80x30 trial's runs, in CI.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = (
                "tests/test_decision_page.py::TestAVisitorsPage::test_the_strip_and_the_three_limits_show_at_load[trial]",
                "tests/test_decision_page.py::TestAVisitorsPage::test_the_strip_follows_a_change[trial]"
            );
        }
        subject system : CleanRoomSimulation;
        objective {
            verify u02;
        }
    }

    verification def <'VC-U03-T'> VC_U03_LimitsTrial {
        doc /*
         * The words the page shows, read from the page running in a stand-in for the browser's
         * document (tests/js/page.mjs) and compared with text made from the batch file and the
         * configuration files: a capped spot not shown clean within the run and only the bound its
         * run confirms, its end less the hold (prompt 114, "longer than" before it); a release
         * size outside the records' range, a traced range reaching outside it, a level below the
         * ladder, and (prompt 120) a time watched shorter than the detections' span each refused
         * in words with no number from the records; and an input no answer can use shown as no
         * answer, with a visible message naming it. The 80x30 trial's runs of these classes
         * ([trial]), run in CI; the product's are VC-U03-P (prompt 120, AUD-22: the case was one,
         * on the machine of record, which read no pass of the trial's runs in CI). Prompt 124: the
         * website's figures hold no number for a spot not shown clean.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = (
                "tests/test_decision_page.py::TestWhatThePageShows[trial]",
                "tests/test_decision_page.py::TestSizesOutsideTheRecords[trial]",
                "tests/test_decision_page.py::TestNoAnswerFromAnInputItCannotUse[trial]",
                "tests/test_decision_page.py::TestTracingBelowTheRecords[trial]",
                "tests/test_decision_page.py::TestFiredSensorsNeedTimes[trial]",
                "tests/test_decision_page.py::TestTheEdgesOfTheRules[trial]",
                "tests/test_decision_page.py::TestTheWindow[trial]",
                "tests/test_decision_page.py::TestParity::test_every_answer_is_the_references",
                "tests/test_site_figures.py::TestTheCommittedFigures::test_the_clean_times_hold_their_summary"
            );
        }
        subject system : CleanRoomSimulation;
        objective {
            verify u03;
        }
    }

    verification def <'VC-U03-P'> VC_U03_LimitsProduct {
        doc /*
         * The same classes on the product's records ([product]), which are local: they skip in
         * CI and run on the machine of record, where the reconciliation reads a failure of any
         * run and the report holds the product's results.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::machineOfRecord;
            tests = (
                "tests/test_decision_page.py::TestWhatThePageShows[product]",
                "tests/test_decision_page.py::TestSizesOutsideTheRecords[product]",
                "tests/test_decision_page.py::TestNoAnswerFromAnInputItCannotUse[product]",
                "tests/test_decision_page.py::TestTracingBelowTheRecords[product]",
                "tests/test_decision_page.py::TestFiredSensorsNeedTimes[product]",
                "tests/test_decision_page.py::TestTheEdgesOfTheRules[product]",
                "tests/test_decision_page.py::TestTheWindow[product]"
            );
            records = "docs/reports/phase7_decision_page.md";
        }
        subject system : CleanRoomSimulation;
        objective {
            verify u03;
        }
    }

    verification def <'VC-U04'> VC_U04_OpensAndAnswers {
        doc /*
         * The page opened in Chrome with its networking refused, double-clicked from its folder and
         * served from a local static server, and every control timed from its change to the next
         * frame painted, on Alex's machine.
         */
        @VerifyMeta {
            method = VerificationMethod::Demonstration;
            runsOn = RunsOn::review;
            records = (
                "docs/reports/probe113/records/browser_file.json",
                "docs/reports/probe113/records/browser_served.json"
            );
        }
        subject system : CleanRoomSimulation;
        objective {
            verify u04;
        }
    }

    verification def <'VC-U05-T'> VC_U05_UnseenFirstTrial {
        doc /*
         * The share of a layout the tool chose (prompt 128): at the settings the page's data hold a
         * share on releases kept out of the choice for, that share before the best layout's own; at
         * any other setting, and where the reader takes the best layout as their own, the share
         * labelled as scored on the releases the layout was chosen on; and the unseen share read
         * for its own records file alone. The 80x30 trial's runs, with made-up unseen shares, in CI.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = (
                "tests/test_decision_page.py::TestTheShareOfAChosenLayout[trial]",
                "tests/test_decision_page.py::TestTheShareOfAChosenLayout::test_the_share_belongs_to_its_own_records"
            );
        }
        subject system : CleanRoomSimulation;
        objective {
            verify u05;
        }
    }

    verification def <'VC-U05-P'> VC_U05_UnseenFirstProduct {
        doc /*
         * The same page on the product's records with the shares measured on them, on the machine of
         * record, which holds the records.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::machineOfRecord;
            tests = "tests/test_decision_page.py::TestTheShareOfAChosenLayout[product]";
            records = "docs/reports/bench_fix.md";
        }
        subject system : CleanRoomSimulation;
        objective {
            verify u05;
        }
    }

    verification def <'VC-U05-R'> VC_U05_UnseenFirstReports {
        doc /*
         * Each coverage of a chosen layout the README and a report written since REQ-U05 quote: the
         * share on releases kept out of the choice first, and any share on the releases the layout
         * was chosen on named as that.
         */
        @VerifyMeta {
            method = VerificationMethod::Inspection;
            runsOn = RunsOn::review;
            records = (
                "README.md",
                "docs/reports/bench_fix.md"
            );
        }
        subject system : CleanRoomSimulation;
        objective {
            verify u05;
        }
    }

    /* --- The flow solve (prompt 117) --- */

    verification def <'VC-S01'> VC_S01_Converged {
        doc /*
          * The stopping rule's conditions on synthetic histories, what the solver hands condition
          * (e) each outer iteration, and the developed Couette flow stopped by the rule.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = (
                "tests/test_stopping.py",
                "tests/test_coupled_solve.py::TestWhatTheSolverExposes",
                "tests/test_turbulent_channel.py"
            );
        }
        subject system : CleanRoomSimulation;
        objective {
            verify s01;
        }
    }

    verification def <'VC-S01-R'> VC_S01_HarnessRows {
        doc /*
          * The Annex 20 room and the product room stopped by the rule on the machine of record
          * (VAL-017 and VAL-018), their rows stored with the benchmarks.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::machineOfRecord;
            tests = "tests/test_annex20.py";
            records = (
                "benchmarks/results.jsonl#val017_216x72",
                "benchmarks/results.jsonl#val018_320x120",
                "docs/reports/ecr002_step8_product.md"
            );
        }
        subject system : CleanRoomSimulation;
        objective {
            verify s01;
        }
    }

    verification def <'VC-S04'> VC_S04_MassConserved {
        doc /*
          * The corrector's residual is the corrected faces' mass imbalance cell by cell.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = (
                "tests/test_pressure.py::TestCorrection",
                "tests/test_pressure.py::TestMassImbalance"
            );
        }
        subject system : CleanRoomSimulation;
        objective {
            verify s04;
        }
    }

    verification def <'VC-S05-I'> VC_S05_Simple {
        doc /*
          * Architecture review: the outer loop is SIMPLE, a momentum prediction then a pressure
          * correction keeping the corrected fields.
         */
        @VerifyMeta {
            method = VerificationMethod::Inspection;
            runsOn = RunsOn::review;
            records = (
                "docs/REVIEW_POLICY.md",
                "CLAUDE.md"
            );
        }
        subject system : CleanRoomSimulation;
        objective {
            verify s05;
        }
    }

    verification def <'VC-S08'> VC_S08_PreconditionedCg {
        doc /*
          * Conjugate gradients against a dense solve, the stop, the floor, the true-residual check
          * and the cap; the multigrid preconditioner's operators, symmetry and positivity, and the
          * two keys' paths bitwise.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = (
                "tests/test_pressure.py::TestConjugateGradient",
                "tests/test_multigrid.py"
            );
        }
        subject system : CleanRoomSimulation;
        objective {
            verify s08;
        }
    }

    verification def <'VC-S10'> VC_S10_Relaxation {
        doc /*
          * The velocity and pressure under-relaxation factors are read from the configuration and
          * refused out of range, and alpha_turbulence with the turbulence section.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = (
                "tests/test_config.py::TestSimConfigInvalidValues::test_alpha_velocity_zero_raises",
                "tests/test_config.py::TestSimConfigInvalidValues::test_alpha_velocity_too_large_raises",
                "tests/test_config.py::TestSimConfigInvalidValues::test_alpha_pressure_negative_raises",
                "tests/test_config.py::TestSimConfigInvalidValues::test_alpha_velocity_at_one_accepted",
                "tests/test_config.py::TestTurbulenceSection",
                "tests/test_momentum.py::TestMomentumSweeps"
            );
        }
        subject system : CleanRoomSimulation;
        objective {
            verify s10;
        }
    }

    verification def <'VC-S12'> VC_S12_DirectImposition {
        doc /*
          * The normal components written on the domain faces exactly, the tangential and outlet
          * data the predictor and the corrector read.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = (
                "tests/test_boundary_staggered.py::TestNormalImposition",
                "tests/test_boundary_staggered.py::TestTangentialData"
            );
        }
        subject system : CleanRoomSimulation;
        objective {
            verify s12;
        }
    }

    verification def <'VC-S13'> VC_S13_FaceVelocities {
        doc /*
          * The face velocities' first two promises bitwise, and the continuity clause remeasured
          * from the exposed faces on VAL-001 at 40x20.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = (
                "tests/test_solver_staggered.py::TestFaceVelocities",
                "tests/test_solver_staggered.py::test_val001_40x20_continuity_remeasured_from_the_exposed_faces"
            );
        }
        subject system : CleanRoomSimulation;
        objective {
            verify s13;
        }
    }

    verification def <'VC-S14'> VC_S14_KEpsilon {
        doc /*
          * Decaying turbulence in both variants (VAL-015), the developed Couette flow (VAL-016),
          * the coupled solve's first outer iteration by hand, the momentum coupling under a varying
          * viscosity, and VAL-024's decay clause.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = (
                "tests/test_decaying_turbulence.py",
                "tests/test_turbulent_channel.py",
                "tests/test_coupled_solve.py",
                "tests/test_viscosity_channel.py",
                "tests/test_momentum.py::TestViscosityFaceRule",
                "tests/test_momentum.py::TestStressSource",
                "tests/test_momentum.py::TestFieldPathAgainstTheProbe",
                "tests/test_line_source.py::TestVal024"
            );
        }
        subject system : CleanRoomSimulation;
        objective {
            verify s14;
        }
    }

    verification def <'VC-S14-R'> VC_S14_ReportedCases {
        doc /*
          * The Annex 20 room, the backward-facing step and the impinging jet: their loaders, data
          * and readers, and their harness rows reported on the machine of record (VAL-017, VAL-019,
          * VAL-020).
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::machineOfRecord;
            tests = (
                "tests/test_annex20.py",
                "tests/test_backward_step.py",
                "tests/test_impinging_jet.py"
            );
            records = (
                "benchmarks/results.jsonl#val017_216x72",
                "benchmarks/results.jsonl#val019_656x60",
                "benchmarks/results.jsonl#val020_272x90",
                "benchmarks/results.jsonl#val018_320x120",
                "docs/reports/ecr002_val017_annex20.md",
                "docs/reports/ecr002_val019_backstep.md",
                "docs/reports/ecr002_val020_impinging_jet.md",
                "docs/reports/ecr002_step8_product.md"
            );
        }
        subject system : CleanRoomSimulation;
        objective {
            verify s14;
        }
    }

    verification def <'VC-S15'> VC_S15_Positive {
        doc /*
          * k and eps positive at every non-SOLID cell: the coupled solve's positivity error, the
          * fields with production on in both variants and schemes against the planted explicit
          * decay, and decaying turbulence.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = (
                "tests/test_coupled_solve.py::TestRefusals::test_a_positivity_error_names_the_outer_iteration",
                "tests/test_turbulence.py::TestPositivity",
                "tests/test_decaying_turbulence.py"
            );
        }
        subject system : CleanRoomSimulation;
        objective {
            verify s15;
        }
    }

    verification def <'VC-S16'> VC_S16_LaminarUnchanged {
        doc /*
          * The None and zero eddy viscosity paths bitwise the laminar solve and prediction.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = (
                "tests/test_solver_staggered.py::TestEddyViscosity",
                "tests/test_momentum.py::TestFieldPathLimits"
            );
        }
        subject system : CleanRoomSimulation;
        objective {
            verify s16;
        }
    }

    verification def <'VC-S17'> VC_S17_WallFunctions {
        doc /*
          * The wall functions against their formulas and the floor, the faces and cells that take
          * one, the developed Couette flow, and the obstacle wall stencil and its hook.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = (
                "tests/test_turbulent_channel.py",
                "tests/test_wall_functions.py",
                "tests/test_momentum.py::TestObstacleWallStencil",
                "tests/test_momentum.py::TestObstacleStencilOnEverySide",
                "tests/test_momentum.py::test_solid_walls_solve_as_the_domain_edges",
                "tests/test_momentum.py::test_an_obstacle_corner_face_adds_nothing_to_the_deferred_source",
                "tests/test_momentum.py::TestWallViscosity"
            );
        }
        subject system : CleanRoomSimulation;
        objective {
            verify s17;
        }
    }

    verification def <'VC-S18'> VC_S18_FixedFlowOutlet {
        doc /*
          * The configuration rules, the resolved velocities, the staggered and concentration faces
          * on a channel, and the product room's balance on four meshes.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = (
                "tests/test_fixed_flow_outlet.py",
                "tests/test_fixed_flow_product.py"
            );
        }
        subject system : CleanRoomSimulation;
        objective {
            verify s18;
        }
    }

    verification def <'VAL-023'> VAL023_TimeOrder {
        doc /*
          * The cavity at Re 100 spun up from rest on a fixed 20x20 grid at four steps: the observed
          * order in time of BDF2 and of its implicit Euler control.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = "tests/test_time_order.py";
        }
        subject system : CleanRoomSimulation;
        objective {
            verify n04;
        }
    }


    verification def <'VC-S12-1'> VC_S12_1 {
        doc /*
          * The tests that pin OBL-S12-1.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = "tests/test_boundary_staggered.py::TestNormalImposition";
        }
        subject system : CleanRoomSimulation;
        objective {
            verify oblS12_1;
        }
    }

    verification def <'VC-S12-2'> VC_S12_2 {
        doc /*
          * The tests that pin OBL-S12-2.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = (
                "tests/test_boundary_staggered.py::TestTangentialData",
                "tests/test_boundary_staggered.py::TestPressureOutletData"
            );
        }
        subject system : CleanRoomSimulation;
        objective {
            verify oblS12_2;
        }
    }

    verification def <'VC-S12-3'> VC_S12_3 {
        doc /*
          * The tests that pin OBL-S12-3.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = (
                "tests/test_boundary_staggered.py::TestFluxAndScales",
                "tests/test_boundary_staggered.py::TestSeededCases"
            );
        }
        subject system : CleanRoomSimulation;
        objective {
            verify oblS12_3;
        }
    }

    verification def <'VC-S12-4'> VC_S12_4 {
        doc /*
          * The tests that pin OBL-S12-4.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = (
                "tests/test_boundary_staggered.py::TestVents",
                "tests/test_boundary_staggered.py::TestVentOrientations"
            );
        }
        subject system : CleanRoomSimulation;
        objective {
            verify oblS12_4;
        }
    }

    verification def <'VC-S12-5'> VC_S12_5 {
        doc /*
          * The tests that pin OBL-S12-5.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = (
                "tests/test_momentum.py::TestVents",
                "tests/test_pressure.py::TestVents",
                "tests/test_solver_staggered.py::TestVents"
            );
        }
        subject system : CleanRoomSimulation;
        objective {
            verify oblS12_5;
        }
    }

    verification def <'VC-S18-1'> VC_S18_1 {
        doc /*
          * The tests that pin OBL-S18-1.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = (
                "tests/test_fixed_flow_outlet.py::TestResolvedVelocities",
                "tests/test_fixed_flow_outlet.py::TestStaggeredFaces"
            );
        }
        subject system : CleanRoomSimulation;
        objective {
            verify oblS18_1;
        }
    }

    verification def <'VC-S12.1-7'> VC_S12_1_7 {
        doc /*
          * The tests that pin OBL-S12.1-7.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = (
                "tests/test_boundary_staggered.py::TestVents::test_the_box_faces_are_the_faces_between_its_cells_and_the_room",
                "tests/test_boundary_staggered.py::TestVents::test_the_vent_masks_mark_the_normal_and_tangential_faces",
                "tests/test_boundary_staggered.py::TestVentOrientations::test_the_vent_masks_mark_every_orientation",
                "tests/test_boundary_staggered.py::TestVentOrientations::test_two_obstacles_with_vents_on_one_face_name_keep_their_own_faces",
                "tests/test_wall_functions.py::TestVents"
            );
        }
        subject system : CleanRoomSimulation;
        objective {
            verify oblS12_1_7;
        }
    }

    verification def <'VC-S09-1'> VC_S09_1 {
        doc /*
          * The tests that pin OBL-S09-1.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = (
                "tests/test_momentum.py::TestPrediction",
                "tests/test_momentum.py::TestCoefficients"
            );
        }
        subject system : CleanRoomSimulation;
        objective {
            verify oblS09_1;
        }
    }

    verification def <'VC-S09-2'> VC_S09_2 {
        doc /*
          * The tests that pin OBL-S09-2.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = "tests/test_momentum.py::TestQuickFaceValues";
        }
        subject system : CleanRoomSimulation;
        objective {
            verify oblS09_2;
        }
    }

    verification def <'VC-S09-3'> VC_S09_3 {
        doc /*
          * The tests that pin OBL-S09-3.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = "tests/test_momentum.py::TestMomentumSweeps";
        }
        subject system : CleanRoomSimulation;
        objective {
            verify oblS09_3;
        }
    }

    verification def <'VC-S14-1'> VC_S14_1 {
        doc /*
          * The tests that pin OBL-S14-1.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = (
                "tests/test_momentum.py::TestFieldPathLimits",
                "tests/test_momentum.py::TestViscosityFaceRule",
                "tests/test_momentum.py::TestStressSource",
                "tests/test_momentum.py::TestWallViscosity"
            );
        }
        subject system : CleanRoomSimulation;
        objective {
            verify oblS14_1;
        }
    }

    verification def <'VC-S17-1'> VC_S17_1 {
        doc /*
          * The tests that pin OBL-S17-1.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = (
                "tests/test_momentum.py::TestObstacleWallStencil",
                "tests/test_momentum.py::TestObstacleStencilOnEverySide"
            );
        }
        subject system : CleanRoomSimulation;
        objective {
            verify oblS17_1;
        }
    }

    verification def <'VC-N04-1'> VC_N04_1 {
        doc /*
          * The tests that pin OBL-N04-1.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = "tests/test_momentum.py::TestTransientTerm";
        }
        subject system : CleanRoomSimulation;
        objective {
            verify oblN04_1;
        }
    }

    verification def <'VC-S04-1'> VC_S04_1 {
        doc /*
          * The tests that pin OBL-S04-1.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = (
                "tests/test_pressure.py::TestMassImbalance",
                "tests/test_pressure.py::TestCorrection"
            );
        }
        subject system : CleanRoomSimulation;
        objective {
            verify oblS04_1;
        }
    }

    verification def <'VC-S08-1'> VC_S08_1 {
        doc /*
          * The tests that pin OBL-S08-1.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = "tests/test_pressure.py::TestConjugateGradient";
        }
        subject system : CleanRoomSimulation;
        objective {
            verify oblS08_1;
        }
    }

    verification def <'VC-S08-2'> VC_S08_2 {
        doc /*
          * The tests that pin OBL-S08-2.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = (
                "tests/test_pressure.py::TestPinCell",
                "tests/test_pressure.py::TestOutletRowsOnAOneCellAxis",
                "tests/test_pressure.py::TestCoefficients"
            );
        }
        subject system : CleanRoomSimulation;
        objective {
            verify oblS08_2;
        }
    }

    verification def <'VC-S08-3'> VC_S08_3 {
        doc /*
          * The tests that pin OBL-S08-3.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = (
                "tests/test_pressure.py::TestCorrection",
                "tests/test_stopping_probe.py"
            );
        }
        subject system : CleanRoomSimulation;
        objective {
            verify oblS08_3;
        }
    }

    verification def <'VC-S08-4'> VC_S08_4 {
        doc /*
          * The tests that pin OBL-S08-4.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = (
                "tests/test_multigrid.py::TestCoarseOperator",
                "tests/test_multigrid.py::TestCycle"
            );
        }
        subject system : CleanRoomSimulation;
        objective {
            verify oblS08_4;
        }
    }

    verification def <'VC-S08-5'> VC_S08_5 {
        doc /*
          * The tests that pin OBL-S08-5.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = (
                "tests/test_multigrid.py::TestPreconditionerChoice",
                "tests/test_multigrid.py::TestMultigridSolve"
            );
        }
        subject system : CleanRoomSimulation;
        objective {
            verify oblS08_5;
        }
    }

    verification def <'VC-S05-1'> VC_S05_1 {
        doc /*
          * The tests that pin OBL-S05-1.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = (
                "tests/test_solver_staggered.py::TestContract",
                "tests/test_solver_staggered.py::TestReferenceVelocity"
            );
        }
        subject system : CleanRoomSimulation;
        objective {
            verify oblS05_1;
        }
    }

    verification def <'VC-S01-1'> VC_S01_1 {
        doc /*
          * The tests that pin OBL-S01-1.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = (
                "tests/test_solver_staggered.py::TestStoppingRule",
                "tests/test_solver_staggered.py::TestCappedCorrections"
            );
        }
        subject system : CleanRoomSimulation;
        objective {
            verify oblS01_1;
        }
    }

    verification def <'VC-S13-2'> VC_S13_2 {
        doc /*
          * The tests that pin OBL-S13-2.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = "tests/test_solver_staggered.py::TestFaceVelocities";
        }
        subject system : CleanRoomSimulation;
        objective {
            verify oblS13_2;
        }
    }

    verification def <'VC-S05-2'> VC_S05_2 {
        doc /*
          * The tests that pin OBL-S05-2.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = (
                "tests/test_warm_start.py::TestFlowState",
                "tests/test_warm_start.py::TestSteadyCheckpoint",
                "tests/test_warm_start.py::TestTheSolveState",
                "tests/test_warm_start.py::TestWarmStart",
                "tests/test_warm_start.py::TestResume",
                "tests/test_warm_start.py::TestPeriodicCheckpoint"
            );
        }
        subject system : CleanRoomSimulation;
        objective {
            verify oblS05_2;
        }
    }

    verification def <'VC-S16-2'> VC_S16_2 {
        doc /*
          * The tests that pin OBL-S16-2.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = (
                "tests/test_solver_staggered.py::TestEddyViscosity",
                "tests/test_momentum.py::TestFieldPathLimits"
            );
        }
        subject system : CleanRoomSimulation;
        objective {
            verify oblS16_2;
        }
    }

    verification def <'VC-N04-2'> VC_N04_2 {
        doc /*
          * The tests that pin OBL-N04-2.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = (
                "tests/test_transient.py::TestArguments",
                "tests/test_transient.py::TestSteps",
                "tests/test_transient.py::TestBoundaries",
                "tests/test_transient.py::TestResume",
                "tests/test_transient.py::TestFixedPoint"
            );
        }
        subject system : CleanRoomSimulation;
        objective {
            verify oblN04_2;
        }
    }

    verification def <'VC-S01-2'> VC_S01_2 {
        doc /*
          * The tests that pin OBL-S01-2.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = (
                "tests/test_stopping.py::test_estimate_is_step_rho_over_one_minus_rho",
                "tests/test_stopping.py::test_no_estimate_one_short_of_the_window_and_one_at_exactly_the_window",
                "tests/test_stopping.py::test_a_stall_never_converges",
                "tests/test_stopping.py::test_continuity_decides_once_the_estimate_is_met",
                "tests/test_stopping.py::test_summed_imbalance_decides_once_the_estimate_and_worst_cell_are_met",
                "tests/test_stopping.py::test_signed_domain_sum_decides_once_the_other_three_are_met",
                "tests/test_stopping.py::test_condition_e_holds_the_stop_until_the_viscosity_settles"
            );
        }
        subject system : CleanRoomSimulation;
        objective {
            verify oblS01_2;
        }
    }

    verification def <'VC-S01-3'> VC_S01_3 {
        doc /*
          * The tests that pin OBL-S01-3.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = (
                "tests/test_stopping.py::test_the_version_is_the_rules",
                "tests/test_stopping.py::test_a_restored_window_answers_as_the_rule_it_came_from",
                "tests/test_stopping.py::test_a_window_that_cannot_have_come_from_a_rule_is_refused",
                "tests/test_stopping.py::test_iteration_state_has_its_seven_fields_in_order",
                "tests/test_solver_staggered.py::TestStoppingRule::test_rule_version_names_the_rule_the_configuration_stops_by"
            );
        }
        subject system : CleanRoomSimulation;
        objective {
            verify oblS01_3;
        }
    }

    verification def <'VC-S15-2'> VC_S15_2 {
        doc /*
          * The tests that pin OBL-S15-2.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = (
                "tests/test_turbulence.py::TestPositivity",
                "tests/test_turbulence.py::TestChecks",
                "tests/test_coupled_solve.py::TestRefusals::test_a_positivity_error_names_the_outer_iteration"
            );
        }
        subject system : CleanRoomSimulation;
        objective {
            verify oblS15_2;
        }
    }

    verification def <'VC-S14-2'> VC_S14_2 {
        doc /*
          * The tests that pin OBL-S14-2.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = (
                "tests/test_turbulence.py::TestTwoKindsOfStep",
                "tests/test_turbulence.py::TestBoundaries",
                "tests/test_turbulence.py::TestStrain",
                "tests/test_turbulence.py::TestTerms",
                "tests/test_turbulence.py::TestAdvectionScheme"
            );
        }
        subject system : CleanRoomSimulation;
        objective {
            verify oblS14_2;
        }
    }

    verification def <'VC-S14-3'> VC_S14_3 {
        doc /*
          * The tests that pin OBL-S14-3.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = "tests/test_turbulence.py::TestConstants";
        }
        subject system : CleanRoomSimulation;
        objective {
            verify oblS14_3;
        }
    }

    verification def <'VC-S17-2'> VC_S17_2 {
        doc /*
          * The tests that pin OBL-S17-2.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = (
                "tests/test_wall_functions.py::TestLogLawFloor",
                "tests/test_wall_functions.py::TestWallViscosity",
                "tests/test_wall_functions.py::TestWallFaceSelection",
                "tests/test_wall_functions.py::TestWallCellValues",
                "tests/test_wall_functions.py::TestTurbulenceBoundaryValues",
                "tests/test_wall_functions.py::TestInflow"
            );
        }
        subject system : CleanRoomSimulation;
        objective {
            verify oblS17_2;
        }
    }

    verification def <'VC-S14-4'> VC_S14_4 {
        doc /*
          * The tests that pin OBL-S14-4.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = (
                "tests/test_coupled_solve.py::TestTheOuterIteration",
                "tests/test_coupled_solve.py::TestWhatTheSolverExposes"
            );
        }
        subject system : CleanRoomSimulation;
        objective {
            verify oblS14_4;
        }
    }

    verification def <'VC-N04-3'> VC_N04_3 {
        doc /*
          * The tests that pin OBL-N04-3.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = (
                "tests/test_forces.py::TestByHand",
                "tests/test_forces.py::TestSteadyFlows",
                "tests/test_forces.py::TestStrouhal",
                "tests/test_forces.py::TestStrouhalEdges"
            );
        }
        subject system : CleanRoomSimulation;
        objective {
            verify oblN04_3;
        }
    }

    /* --- Operating the room (prompt 118) --- */

    verification def <'VC-A02'> VC_A02_SensorsConfigured {
        doc /*
          * The register's Verified By says Unit test: the loader's tests of the sensors section
          * (read from the YAML, refused outside the domain or named twice) and the monitor's
          * reading of each sensor at the cell of its position.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = (
                "tests/test_config.py::TestSimConfigValid::test_sensors_parsed",
                "tests/test_config.py::TestSimConfigInvalidValues::test_sensor_out_of_domain_x_raises",
                "tests/test_config.py::TestSimConfigInvalidValues::test_sensor_out_of_domain_y_raises",
                "tests/test_config.py::TestSimConfigInvalidValues::test_two_sensors_of_one_name_are_refused",
                "tests/test_monitor.py::TestConstruction::test_each_sensor_reads_the_cell_of_sensor_cells"
            );
        }
        subject system : CleanRoomSimulation;
        objective {
            verify a02;
        }
    }

    verification def <'VC-A03'> VC_A03_CumulativeThresholds {
        doc /*
          * The two forms of the thresholds and their cumulative comparison: the size mapping and
          * the ISO class number read by the loader, the channels formed, an alert, a map, the
          * recovery and the frames' readers opening on the sum exactly at the limit, a run's maps
          * the channels of its own fields, each record's counting read back, and no ranking or role
          * search over two countings.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = (
                "tests/test_config.py::TestSimConfigValid::test_thresholds_parsed",
                "tests/test_config.py::TestClassThresholdsKeys",
                "tests/test_monitor.py::TestIsoClass",
                "tests/test_cumulative_counting.py",
                "tests/test_alert_latency.py::TestCumulativeMaps",
                "tests/test_io_manager.py::TestCountingMarks",
                "tests/test_placement.py::TestRank",
                "tests/test_placement.py::TestAddAllClear"
            );
        }
        subject system : CleanRoomSimulation;
        objective {
            verify a03;
        }
    }

    verification def <'VC-A04'> VC_A04_LatencyPerSensor {
        doc /*
          * On an 80x30 door opened twice, the run record's latencies from the monitor and from the
          * arrival maps at the sensors' cells agree bitwise and equal the stored sensor series'
          * rule; the rule on planted series.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = (
                "tests/test_time_integration.py::TestArrivalMaps",
                "tests/test_monitor.py::TestLatencies"
            );
        }
        subject system : CleanRoomSimulation;
        objective {
            verify a04;
        }
    }

    verification def <'VC-A05'> VC_A05_LayoutsScoredAndSearched {
        doc /*
          * The door, the breach and the dust release on 80x30, the units from the run files alone,
          * the file's four sensors and the searched four scored over the same units and ranked, the
          * searched no worse under each rule, the free optimum bounding the mountable; the rules,
          * the search against brute force and the candidates on planted maps and a small mesh.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = (
                "tests/test_sensor_evaluation.py",
                "tests/test_placement.py::TestScore",
                "tests/test_placement.py::TestSearch",
                "tests/test_placement.py::TestRank",
                "tests/test_placement.py::TestCandidates"
            );
        }
        subject system : CleanRoomSimulation;
        objective {
            verify a05;
        }
    }

    verification def <'VC-A07'> VC_A07_ClearTimes {
        doc /*
          * The per-cell clear times, the layout's and the room's clear times, the premature
          * interval and the area fraction, read from run files, among them one whose frames put a
          * channel at its limit by the sum alone.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = (
                "tests/test_placement.py::TestClearTimes",
                "tests/test_placement.py::TestClearScore",
                "tests/test_placement.py::TestClearUnitsFromRuns"
            );
        }
        subject system : CleanRoomSimulation;
        objective {
            verify a07;
        }
    }


    verification def <'VC-T16-1'> VC_T16_1 {
        doc /*
          * The tests that pin OBL-T16-1.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = "tests/test_scenarios.py::TestIntervals";
        }
        subject system : CleanRoomSimulation;
        objective {
            verify oblT16_1;
        }
    }

    verification def <'VC-T16-2'> VC_T16_2 {
        doc /*
          * The tests that pin OBL-T16-2.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = (
                "tests/test_scenarios.py::TestFlowStates",
                "tests/test_scenarios.py::test_the_seal_leaks_slot_and_the_returns_that_take_it",
                "tests/test_scenarios.py::test_the_joined_supply_is_the_base_velocity_layer_to_rounding"
            );
        }
        subject system : CleanRoomSimulation;
        objective {
            verify oblT16_2;
        }
    }

    verification def <'VC-T16-3'> VC_T16_3 {
        doc /*
          * The tests that pin OBL-T16-3.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = "tests/test_scenarios.py::TestFieldsAndConditions";
        }
        subject system : CleanRoomSimulation;
        objective {
            verify oblT16_3;
        }
    }

    verification def <'VC-T16-4'> VC_T16_4 {
        doc /*
          * The tests that pin OBL-T16-4.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = (
                "tests/test_scenarios.py::TestIntervals::test_a_configuration_without_a_scenario_is_refused",
                "tests/test_scenarios.py::TestIntervals::test_a_mesh_of_another_grid_is_refused",
                "tests/test_scenarios.py::TestVentFailures"
            );
        }
        subject system : CleanRoomSimulation;
        objective {
            verify oblT16_4;
        }
    }

    verification def <'VC-T17-1'> VC_T17_1 {
        doc /*
          * The tests that pin OBL-T17-1.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = "tests/test_scenarios.py::TestSources";
        }
        subject system : CleanRoomSimulation;
        objective {
            verify oblT17_1;
        }
    }

    verification def <'VC-A05-1'> VC_A05_1 {
        doc /*
          * The tests that pin OBL-A05-1.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = (
                "tests/test_placement.py::TestArrivalFromFrames",
                "tests/test_placement.py::TestArrivalFromRun"
            );
        }
        subject system : CleanRoomSimulation;
        objective {
            verify oblA05_1;
        }
    }

    verification def <'VC-A05-2'> VC_A05_2 {
        doc /*
          * The tests that pin OBL-A05-2.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = "tests/test_placement.py::TestLatencyAndUnits";
        }
        subject system : CleanRoomSimulation;
        objective {
            verify oblA05_2;
        }
    }

    verification def <'VC-A05-3'> VC_A05_3 {
        doc /*
          * The tests that pin OBL-A05-3.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = (
                "tests/test_placement.py::TestScore",
                "tests/test_placement.py::TestSearch"
            );
        }
        subject system : CleanRoomSimulation;
        objective {
            verify oblA05_3;
        }
    }

    verification def <'VC-A05-4'> VC_A05_4 {
        doc /*
          * The tests that pin OBL-A05-4.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = "tests/test_placement.py::TestRank";
        }
        subject system : CleanRoomSimulation;
        objective {
            verify oblA05_4;
        }
    }

    verification def <'VC-A05-5'> VC_A05_5 {
        doc /*
          * The tests that pin OBL-A05-5.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = (
                "tests/test_placement.py::TestCandidates",
                "tests/test_placement.py::TestCandidatesOverScenarios"
            );
        }
        subject system : CleanRoomSimulation;
        objective {
            verify oblA05_5;
        }
    }

    verification def <'VC-A05-6'> VC_A05_6 {
        doc /*
          * The tests that pin OBL-A05-6.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = "tests/test_placement.py::TestFlowSwitch";
        }
        subject system : CleanRoomSimulation;
        objective {
            verify oblA05_6;
        }
    }

    verification def <'VC-A03-3'> VC_A03_3 {
        doc /*
          * The tests that pin OBL-A03-3.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = (
                "tests/test_cumulative_counting.py::TestRecords",
                "tests/test_placement.py::TestRank::test_layouts_scored_over_two_countings_are_not_ranked",
                "tests/test_placement.py::TestAddAllClear::test_detection_and_all_clear_units_of_two_countings_are_refused"
            );
        }
        subject system : CleanRoomSimulation;
        objective {
            verify oblA03_3;
        }
    }

    verification def <'VC-A07-1'> VC_A07_1 {
        doc /*
          * The tests that pin OBL-A07-1.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = (
                "tests/test_placement.py::TestClearTimes",
                "tests/test_placement.py::TestScenarioEnd",
                "tests/test_placement.py::TestClearUnitsFromRuns"
            );
        }
        subject system : CleanRoomSimulation;
        objective {
            verify oblA07_1;
        }
    }

    verification def <'VC-A07-2'> VC_A07_2 {
        doc /*
          * The tests that pin OBL-A07-2.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = "tests/test_placement.py::TestClearScore";
        }
        subject system : CleanRoomSimulation;
        objective {
            verify oblA07_2;
        }
    }

    verification def <'VC-A07-3'> VC_A07_3 {
        doc /*
          * The tests that pin OBL-A07-3.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = "tests/test_placement.py::TestAddAllClear";
        }
        subject system : CleanRoomSimulation;
        objective {
            verify oblA07_3;
        }
    }

    verification def <'VC-S06-1'> VC_S06_1 {
        doc /*
         * The tests that pin OBL-S06-1. Two of them run on Linux alone (the child's inherited
         * file, the file held by another process), as CI's test job does; elsewhere they skip
         * with a reason that names the platform, which the tool reads as not run here, neither a
         * pass nor a failure (prompt 119).
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = (
                "tests/test_device_safeguards.py::TestTheLock::test_a_second_process_waits_for_the_lock_then_runs",
                "tests/test_device_safeguards.py::TestTheLock::test_a_lock_is_freed_when_its_holder_is_killed",
                "tests/test_device_safeguards.py::TestTheLock::test_an_unheld_lock_has_no_file_to_hand_on",
                "tests/test_device_safeguards.py::TestTheLock::test_a_held_lock_is_not_taken_twice_nor_an_unheld_one_released",
                "tests/test_device_safeguards.py::TestTheLock::test_a_holder_whose_file_cannot_be_read_is_unknown",
                "tests/test_device_safeguards.py::TestTheLock::test_a_lock_handed_to_a_child_is_held_through_its_file",
                "tests/test_device_safeguards.py::TestTheInheritedFile::test_a_descriptor_of_another_file_is_refused",
                "tests/test_device_safeguards.py::TestTheInheritedFile::test_a_descriptor_where_the_lock_file_is_gone_is_refused",
                "tests/test_device_safeguards.py::TestTheInheritedFile::test_a_descriptor_that_is_not_open_is_refused",
                "tests/test_device_safeguards.py::TestTheInheritedFile::test_the_lock_files_descriptor_is_taken_where_nobody_else_holds_it",
                "tests/test_device_safeguards.py::TestTheInheritedFile::test_the_lock_file_held_by_another_process_is_refused",
                "tests/test_device_safeguards.py::TestTheOrder"
            );
        }
        subject system : CleanRoomSimulation;
        objective {
            verify oblS06_1;
        }
    }

    /* --- The compiled core and the product scripts (prompt 119) --- */

    verification def <'VC-S06'> VC_S06_ReferenceAndCompiled {
        doc /*
          * The register's Verified By: tests/test_core_parity.py, the building blocks against the
          * reference, and the Phase 6 end-to-end benchmark, whole runs of the five product
          * scenarios on the core against the reference's; with the backend's run of a scenario on
          * both backends. The core is not built in CI's test job, so its tests are collected there
          * and run in the core job and on the machine of record.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::machineOfRecord;
            tests = (
                "tests/test_core_parity.py",
                "tests/test_core_backend.py"
            );
            records = (
                "docs/reports/phase6_end_to_end.md",
                "docs/reports/phase6_gate_report.md"
            );
        }
        subject system : CleanRoomSimulation;
        objective {
            verify s06;
        }
    }

    verification def <'VC-N03'> VC_N03_ParityAtTwoLevels {
        doc /*
          * Level 1: the parity modules of the CPU core and the device, each block against the
          * reference given the same inputs; level 2: the run comparison of the five product
          * scenarios on 80x30 and of the probe's runs on 320x120 within ADR-017 H's band
          * (docs/reports/phase6_end_to_end.md). Run on the machine of record and, for the CPU core,
          * in CI's core job.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::machineOfRecord;
            tests = (
                "tests/test_core_parity.py",
                "tests/test_core_march.py",
                "tests/test_core_momentum.py",
                "tests/test_core_pressure.py",
                "tests/test_core_turbulence.py",
                "tests/test_core_flow.py",
                "tests/test_core_cuda_transport.py",
                "tests/test_core_cuda_march.py",
                "tests/test_core_cuda_momentum.py",
                "tests/test_core_cuda_pressure.py",
                "tests/test_core_cuda_turbulence.py",
                "tests/test_core_cuda_flow.py"
            );
            records = (
                "docs/reports/phase6_end_to_end.md",
                "docs/reports/phase6_gate_report.md"
            );
        }
        subject system : CleanRoomSimulation;
        objective {
            verify n03;
        }
    }

    verification def <'VC-V01'> VC_V01_Videos {
        doc /*
          * Manual review: the reviewer watches each scenario's video and checks that it shows the
          * contamination's evolution over the run (docs/reports/phase7_visualize.md, prompt 109).
         */
        @VerifyMeta {
            method = VerificationMethod::Inspection;
            runsOn = RunsOn::review;
            records = "docs/reports/phase7_visualize.md";
        }
        subject system : CleanRoomSimulation;
        objective {
            verify v01;
        }
    }

    verification def <'VC-V02'> VC_V02_ChannelAndDeposition {
        doc /*
          * Manual review: the videos show the 0.5 um channel in the air, and the deposition figure
          * compares the smallest and largest classes by the share each deposits, from the run
          * files' last budgets.
         */
        @VerifyMeta {
            method = VerificationMethod::Inspection;
            runsOn = RunsOn::review;
            records = (
                "docs/reports/phase7_visualize.md",
                "docs/reports/phase7_deposition.png"
            );
        }
        subject system : CleanRoomSimulation;
        objective {
            verify v02;
        }
    }

    verification def <'VC-V03'> VC_V03_LayoutsOverlaid {
        doc /*
          * Manual review: the configured and the searched layouts are drawn over the room, each
          * sensor's state changing when the channel shown reaches its threshold.
         */
        @VerifyMeta {
            method = VerificationMethod::Inspection;
            runsOn = RunsOn::review;
            records = "docs/reports/phase7_visualize.md";
        }
        subject system : CleanRoomSimulation;
        objective {
            verify v03;
        }
    }

    verification def <'VC-V03-T'> VC_V03_SensorStates {
        doc /*
          * The register's test: a sensor on at or above the channel's limit, read as the channel's
          * sum, each layout reading its own cells.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = "tests/test_visualize.py::TestChannel";
        }
        subject system : CleanRoomSimulation;
        objective {
            verify v03;
        }
    }

    verification def <'VAL-008'> VAL008_GridConvergence {
        doc /*
          * The observed order of the limited transport scheme on a smooth monotone front, the
          * Courant number halved per refinement, within 0.2 of 2 between the grid pairs whose
          * coarser grid holds at least ten cells across the front; the upwind control, the
          * instrument's own tests and the plants that must fail the criterion.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = (
                "tests/test_grid_convergence.py::TestInstrument",
                "tests/test_grid_convergence.py::test_front_converges_at_second_order_val008",
                "tests/test_grid_convergence.py::test_upwind_control_reads_first_order_on_the_front_val008",
                "tests/test_grid_convergence.py::test_limiter_forced_to_upwind_fails_the_criterion_and_not_the_control_val008",
                "tests/test_grid_convergence.py::test_courant_number_held_fixed_fails_the_criterion_val008",
                "tests/test_grid_convergence.py::test_exact_front_shifted_by_one_cell_fails_the_criterion_val008"
            );
        }
        subject system : CleanRoomSimulation;
        objective {
            verify n02;
        }
    }

    verification def <'VC-N03-1'> VC_N03_1 {
        doc /*
          * The tests that pin OBL-N03-1.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::machineOfRecord;
            tests = "tests/test_core_parity.py";
            records = "docs/reports/phase6_gate_report.md";
        }
        subject system : CleanRoomSimulation;
        objective {
            verify oblN03_1;
        }
    }

    verification def <'VC-N03-2'> VC_N03_2 {
        doc /*
          * The tests that pin OBL-N03-2.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::machineOfRecord;
            tests = (
                "tests/test_core_parity.py",
                "tests/test_core_march.py",
                "tests/test_core_momentum.py",
                "tests/test_core_pressure.py",
                "tests/test_core_turbulence.py",
                "tests/test_core_flow.py"
            );
            records = "docs/reports/phase6_gate_report.md";
        }
        subject system : CleanRoomSimulation;
        objective {
            verify oblN03_2;
        }
    }

    verification def <'VC-N03-3'> VC_N03_3 {
        doc /*
          * The tests that pin OBL-N03-3.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::machineOfRecord;
            tests = (
                "tests/test_core_parity.py",
                "tests/test_core_march.py",
                "tests/test_core_pressure.py",
                "tests/test_core_turbulence.py",
                "tests/test_core_backend.py"
            );
            records = "docs/reports/phase6_gate_report.md";
        }
        subject system : CleanRoomSimulation;
        objective {
            verify oblN03_3;
        }
    }

    verification def <'VC-N03-4'> VC_N03_4 {
        doc /*
          * The tests that pin OBL-N03-4.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::machineOfRecord;
            tests = (
                "tests/test_core_momentum.py",
                "tests/test_core_pressure.py",
                "tests/test_core_turbulence.py",
                "tests/test_core_flow.py"
            );
            records = "docs/reports/phase6_gate_report.md";
        }
        subject system : CleanRoomSimulation;
        objective {
            verify oblN03_4;
        }
    }

    verification def <'VC-N03-5'> VC_N03_5 {
        doc /*
          * The tests that pin OBL-N03-5.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::machineOfRecord;
            tests = (
                "tests/test_core_turbulence.py",
                "tests/test_core_cuda_turbulence.py"
            );
            records = (
                "docs/reports/phase6_gate_report.md",
                "docs/reports/phase6_device_elementary.md"
            );
        }
        subject system : CleanRoomSimulation;
        objective {
            verify oblN03_5;
        }
    }

    verification def <'VC-N03-6'> VC_N03_6 {
        doc /*
          * The tests that pin OBL-N03-6.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::machineOfRecord;
            tests = (
                "tests/test_core_cuda_transport.py",
                "tests/test_core_cuda_march.py",
                "tests/test_core_cuda_momentum.py",
                "tests/test_core_cuda_pressure.py",
                "tests/test_core_cuda_turbulence.py",
                "tests/test_core_cuda_flow.py"
            );
            records = (
                "docs/reports/phase6_gate_report.md",
                "docs/reports/phase6_device_flow.md"
            );
        }
        subject system : CleanRoomSimulation;
        objective {
            verify oblN03_6;
        }
    }

    verification def <'VC-N03-7'> VC_N03_7 {
        doc /*
          * The tests that pin OBL-N03-7.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::machineOfRecord;
            tests = "tests/test_compare_runs.py";
            records = (
                "docs/reports/phase6_end_to_end.md",
                "docs/reports/phase6_gate_report.md"
            );
        }
        subject system : CleanRoomSimulation;
        objective {
            verify oblN03_7;
        }
    }

    verification def <'VC-S06-2'> VC_S06_2 {
        doc /*
          * The tests that pin OBL-S06-2.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::machineOfRecord;
            tests = (
                "tests/test_core_backend.py",
                "tests/test_config.py"
            );
            records = "docs/reports/phase6_backend.md";
        }
        subject system : CleanRoomSimulation;
        objective {
            verify oblS06_2;
        }
    }

    verification def <'VC-S06-3'> VC_S06_3 {
        doc /*
          * The tests that pin OBL-S06-3.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::machineOfRecord;
            tests = "tests/test_core_backend.py";
            records = (
                "docs/reports/phase6_backend.md",
                "docs/reports/phase6_gate_report.md"
            );
        }
        subject system : CleanRoomSimulation;
        objective {
            verify oblS06_3;
        }
    }

    verification def <'VC-S06-4'> VC_S06_4 {
        doc /*
          * The tests that pin OBL-S06-4.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::machineOfRecord;
            tests = "tests/test_core_march.py";
            records = "docs/reports/phase6_march.md";
        }
        subject system : CleanRoomSimulation;
        objective {
            verify oblS06_4;
        }
    }

    verification def <'VC-S06-5'> VC_S06_5 {
        doc /*
          * The tests that pin OBL-S06-5.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::machineOfRecord;
            tests = "tests/test_core_backend.py";
            records = "docs/reports/phase6_gate_report.md";
        }
        subject system : CleanRoomSimulation;
        objective {
            verify oblS06_5;
        }
    }

    verification def <'VC-S06-6'> VC_S06_6 {
        doc /*
          * The tests that pin OBL-S06-6.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::machineOfRecord;
            tests = (
                "tests/test_device_safeguards.py::TestTheResume",
                "tests/test_device_safeguards.py::test_an_error_that_is_not_the_devices_has_no_number_and_no_place",
                "tests/test_device_safeguards.py::test_the_resume_record_round_trips_and_is_refused_where_not_json"
            );
            records = "docs/reports/phase6_host_work.md";
        }
        subject system : CleanRoomSimulation;
        objective {
            verify oblS06_6;
        }
    }

    verification def <'VC-S06-7'> VC_S06_7 {
        doc /*
          * The tests that pin OBL-S06-7.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = (
                "tests/test_run_scenario_interrupt.py::TestTheInterrupt",
                "tests/test_run_scenario_interrupt.py::TestTheChildEndsWithItsParent",
                "tests/test_run_scenario_interrupt.py::test_a_child_not_started_by_the_runner_makes_no_request",
                "tests/test_run_scenario_interrupt.py::test_a_parent_that_is_not_a_process_id_is_refused",
                "tests/test_run_scenario_interrupt.py::test_a_grace_period_that_is_not_a_time_is_refused",
                "tests/test_run_scenario_interrupt.py::test_the_grace_period_is_thirty_seconds_unless_switched"
            );
        }
        subject system : CleanRoomSimulation;
        objective {
            verify oblS06_7;
        }
    }

    verification def <'VC-V01-2'> VC_V01_2 {
        doc /*
          * The tests that pin OBL-V01-2.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = (
                "tests/test_visualize.py::TestClock",
                "tests/test_visualize.py::TestFlow"
            );
        }
        subject system : CleanRoomSimulation;
        objective {
            verify oblV01_2;
        }
    }

    verification def <'VC-V02-1'> VC_V02_1 {
        doc /*
          * The tests that pin OBL-V02-1.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = (
                "tests/test_visualize.py::TestTable",
                "tests/test_visualize.py::TestDeposition"
            );
        }
        subject system : CleanRoomSimulation;
        objective {
            verify oblV02_1;
        }
    }

    verification def <'VC-V03-1'> VC_V03_1 {
        doc /*
          * The tests that pin OBL-V03-1.
         */
        @VerifyMeta {
            method = VerificationMethod::Test;
            runsOn = RunsOn::ci;
            tests = (
                "tests/test_visualize.py::TestChannel",
                "tests/test_visualize.py::TestLatency"
            );
        }
        subject system : CleanRoomSimulation;
        objective {
            verify oblV03_1;
        }
    }
}
