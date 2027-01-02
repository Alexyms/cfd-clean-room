<!-- GENERATED from System-model/*.sysml (model hash a540df1ba47fa766). Do not edit by hand. -->
# Traceability matrix

- Model: `System-model/` (00_types.sysml, 01_context.sysml, 02_interfaces.sysml, 03_architecture.sysml, 03_logical.sysml, 04_behavior.sysml, 05_requirements.sysml, 06_verification.sysml, 07_views.sysml)
- Model hash: `a540df1ba47fa766`
- Regenerate: `scripts/sysml.ps1 all` (Windows) or `bash scripts/sysml_wsl.sh all` (WSL2)

A result is never written here or in the model (ADR-019 D.3). A case that runs in CI is settled by the test run's own JUnit XML, which `sysml_tool.py reconcile --junit FILE` reads; a case run on the machine of record names the report that holds its result.

| Requirement | Satisfied by | Case | Method | Runs on | Pending on | Tests | Records |
|---|---|---|---|---|---|---|---|
| REQ-A01 | watchTheSensors | VAL-009 | Test | ci | - | `tests/test_alert_latency.py` | - |
| REQ-A02 | watchTheSensors | VC-A02 | Test | ci | - | `tests/test_config.py::TestSimConfigValid::test_sensors_parsed`<br>`tests/test_config.py::TestSimConfigInvalidValues::test_sensor_out_of_domain_x_raises`<br>`tests/test_config.py::TestSimConfigInvalidValues::test_sensor_out_of_domain_y_raises`<br>`tests/test_config.py::TestSimConfigInvalidValues::test_two_sensors_of_one_name_are_refused`<br>`tests/test_monitor.py::TestConstruction::test_each_sensor_reads_the_cell_of_sensor_cells` | - |
| REQ-A03 | watchTheSensors | VC-A03 | Test | ci | - | `tests/test_config.py::TestSimConfigValid::test_thresholds_parsed`<br>`tests/test_config.py::TestClassThresholdsKeys`<br>`tests/test_monitor.py::TestIsoClass`<br>`tests/test_cumulative_counting.py`<br>`tests/test_alert_latency.py::TestCumulativeMaps`<br>`tests/test_io_manager.py::TestCountingMarks`<br>`tests/test_placement.py::TestRank`<br>`tests/test_placement.py::TestAddAllClear` | - |
| REQ-A04 | watchTheSensors | VC-A04 | Test | ci | - | `tests/test_time_integration.py::TestArrivalMaps`<br>`tests/test_monitor.py::TestLatencies` | - |
| REQ-A05 | supportDecisions | VC-A05 | Test | ci | - | `tests/test_sensor_evaluation.py`<br>`tests/test_placement.py::TestScore`<br>`tests/test_placement.py::TestSearch`<br>`tests/test_placement.py::TestRank`<br>`tests/test_placement.py::TestCandidates` | - |
| REQ-A06 | watchTheSensors | VAL-009 | Test | ci | - | `tests/test_alert_latency.py` | - |
| REQ-A06 | watchTheSensors | VC-A06-I | Inspection | review | - | - | `docs/REVIEW_POLICY.md`<br>`CLAUDE.md` |
| REQ-A07 | supportDecisions | VC-A07 | Test | ci | - | `tests/test_placement.py::TestClearTimes`<br>`tests/test_placement.py::TestClearScore`<br>`tests/test_placement.py::TestClearUnitsFromRuns` | - |
| REQ-A08 | watchTheSensors | VC-D15-1 | Test | ci | - | `tests/test_alert_latency.py::TestScenarioRun::test_the_stored_readings_are_the_frames_cell_values`<br>`tests/test_alert_latency.py::TestScenarioRun::test_the_alert_table_is_the_one_the_sensor_series_implies`<br>`tests/test_alert_latency.py::TestRestart`<br>`tests/test_monitor.py::TestState`<br>`tests/test_io_manager.py::TestAlerts` | - |
| REQ-C01 | defineTheRoom | VC-C01-I | Inspection | review | - | - | `docs/REVIEW_POLICY.md`<br>`CLAUDE.md` |
| REQ-C02 | defineTheRoom | VC-C02 | Test | ci | - | `tests/test_config.py::TestSimConfigMissingSections`<br>`tests/test_config.py::TestSimConfigMissingKeys`<br>`tests/test_config.py::TestSimConfigInvalidValues`<br>`tests/test_config.py::TestFiniteNumbers` | - |
| REQ-C03 | defineTheRoom | VC-C03 | Test | ci | - | `tests/test_config.py::TestScenarioInheritance`<br>`tests/test_config.py::test_the_reference_scenarios_extend_the_default_room` | - |
| REQ-C04 | defineTheRoom | VC-C04-I | Inspection | review | - | - | `docs/REVIEW_POLICY.md`<br>`CLAUDE.md` |
| REQ-D01 | supportDecisions | VC-D01 | Test | ci | - | `tests/test_release_batch.py::TestTheRoom`<br>`tests/test_release_batch.py::TestTheStop`<br>`tests/test_release_batch.py::TestTheRuns`<br>`tests/test_release_batch.py::TestTheRecordContract` | - |
| REQ-D01 | supportDecisions | VC-D01-I | Inspection | review | - | - | `System-model/generated/RECORDS.json` |
| REQ-D02 | supportDecisions | VC-D02 | Test | ci | - | `tests/test_decision_reference.py::TestDetection` | - |
| REQ-D03 | supportDecisions | VC-D03 | Test | ci | - | `tests/test_decision_reference.py::TestCoverage`<br>`tests/test_release_batch.py::TestTheReferenceOnTheBatch` | - |
| REQ-D04 | supportDecisions | VC-D04 | Test | ci | - | `tests/test_decision_reference.py::TestPlacement`<br>`tests/test_decision_reference.py::TestTheCandidateRule`<br>`tests/test_decision_reference.py::TestTheRulesConfiguration`<br>`tests/test_release_batch.py::TestTheCandidateRules`<br>`tests/test_release_batch.py::TestTheCandidateRulesPlants`<br>`tests/test_decision_page.py::TestTheCandidateRules` | - |
| REQ-D04 | supportDecisions | VC-D04-F | Test | ci | - | `tests/test_failed_room.py::TestTheReport`<br>`tests/test_failed_room.py::TestTheGaps`<br>`tests/test_failed_room.py::test_the_failed_room_holds_every_recorded_point_of_the_designed`<br>`tests/test_site_figures.py::TestTheReaderOfARoom`<br>`tests/test_site_figures.py::TestCarried`<br>`tests/test_config.py::test_the_failed_room_is_the_vents_file_after_two_failures`<br>`tests/test_release_batch.py::TestTheRoom::test_a_venting_rooms_batch_is_the_defaults_in_its_own_room` | - |
| REQ-D04 | supportDecisions | VC-D04-P | Test | machineOfRecord | - | `tests/test_failed_room.py::test_the_numbers_are_the_batches` | `docs/reports/failed_room.md` |
| REQ-D05 | supportDecisions | VC-D05 | Test | ci | - | `tests/test_decision_reference.py::TestBacktracking`<br>`tests/test_decision_reference.py::TestCausality`<br>`tests/test_decision_reference.py::TestTheWindow` | - |
| REQ-D06 | supportDecisions | VC-D06 | Test | ci | - | `tests/test_decision_reference.py::TestCleanTime`<br>`tests/test_decision_reference.py::TestTheMedian`<br>`tests/test_release_batch.py::TestTheReferenceOnTheBatch::test_the_batch_and_the_reference_hold_one_clean_boundary` | - |
| REQ-D07 | decision_page | VC-D07 | Test | ci | - | `tests/test_decision_page.py::TestParity`<br>`tests/test_decision_page.py::TestNoNetwork` | - |
| REQ-D08 | supportDecisions | VC-D08 | Test | ci | a second room (Phase 8, in 3D) | - | - |
| REQ-D09 | supportDecisions | VC-D09 | Test | ci | - | `tests/test_quick_estimate.py::TestTheMatrix`<br>`tests/test_quick_estimate.py::TestTheMarch`<br>`tests/test_quick_estimate.py::TestWhatIsReadFromTheBatch`<br>`tests/test_quick_estimate.py::TestTheRefusal`<br>`tests/test_quick_estimate.py::TestTheStates`<br>`tests/test_quick_estimate.py::TestTheChoice`<br>`tests/test_quick_estimate.py::TestTheGate`<br>`tests/test_quick_estimate.py::TestTheScript`<br>`tests/test_planned_failures.py::TestTheReport`<br>`tests/test_planned_failures.py::TestTheGateOnRecord`<br>`tests/test_planned_failures.py::TestTheTables` | - |
| REQ-D09 | supportDecisions | VC-D09-P | Test | machineOfRecord | - | `tests/test_planned_failures.py::test_the_numbers_are_the_records` | `docs/reports/planned_failures.md` |
| REQ-N01 | solver_transport | VC-N01 | Test | ci | - | `tests/test_solver_transport.py::TestStableDt`<br>`tests/test_solver_transport.py::TestArgumentChecks::test_a_step_above_stable_dt_raises` | - |
| REQ-N02 | carryTheParticles | VAL-008 | Test | ci | - | `tests/test_grid_convergence.py::TestInstrument`<br>`tests/test_grid_convergence.py::test_front_converges_at_second_order_val008`<br>`tests/test_grid_convergence.py::test_upwind_control_reads_first_order_on_the_front_val008`<br>`tests/test_grid_convergence.py::test_limiter_forced_to_upwind_fails_the_criterion_and_not_the_control_val008`<br>`tests/test_grid_convergence.py::test_courant_number_held_fixed_fails_the_criterion_val008`<br>`tests/test_grid_convergence.py::test_exact_front_shifted_by_one_cell_fails_the_criterion_val008` | - |
| REQ-N03 | cpu_core, device_core, march_records | VC-N03 | Test | machineOfRecord | - | `tests/test_core_parity.py`<br>`tests/test_core_march.py`<br>`tests/test_core_momentum.py`<br>`tests/test_core_pressure.py`<br>`tests/test_core_turbulence.py`<br>`tests/test_core_flow.py`<br>`tests/test_core_cuda_transport.py`<br>`tests/test_core_cuda_march.py`<br>`tests/test_core_cuda_momentum.py`<br>`tests/test_core_cuda_pressure.py`<br>`tests/test_core_cuda_turbulence.py`<br>`tests/test_core_cuda_flow.py` | `docs/reports/phase6_end_to_end.md`<br>`docs/reports/phase6_gate_report.md` |
| REQ-N04 | solver_staggered | VAL-023 | Test | ci | - | `tests/test_time_order.py` | - |
| REQ-S01 | solveTheAirflow | VAL-001 | Test | ci | - | `tests/test_poiseuille.py` | - |
| REQ-S01 | solveTheAirflow | VAL-002 | Test | ci | - | `tests/test_lid_cavity.py` | - |
| REQ-S01 | solveTheAirflow | VC-S01 | Test | ci | - | `tests/test_stopping.py`<br>`tests/test_coupled_solve.py::TestWhatTheSolverExposes`<br>`tests/test_turbulent_channel.py` | - |
| REQ-S01 | solveTheAirflow | VC-S01-R | Test | machineOfRecord | - | `tests/test_annex20.py` | `benchmarks/results.jsonl#val017_216x72`<br>`benchmarks/results.jsonl#val018_320x120`<br>`docs/reports/ecr002_step8_product.md` |
| REQ-S02 | solveTheAirflow | VAL-001 | Test | ci | - | `tests/test_poiseuille.py` | - |
| REQ-S03 | solveTheAirflow | VAL-002 | Test | ci | - | `tests/test_lid_cavity.py` | - |
| REQ-S04 | solveTheAirflow | VAL-001 | Test | ci | - | `tests/test_poiseuille.py` | - |
| REQ-S04 | solveTheAirflow | VAL-002 | Test | ci | - | `tests/test_lid_cavity.py` | - |
| REQ-S04 | solveTheAirflow | VAL-007 | Test | ci | - | `tests/test_conservation.py` | - |
| REQ-S04 | solveTheAirflow | VC-S04 | Test | ci | - | `tests/test_pressure.py::TestCorrection`<br>`tests/test_pressure.py::TestMassImbalance` | - |
| REQ-S05 | solver_staggered | VC-S05-I | Inspection | review | - | - | `docs/REVIEW_POLICY.md`<br>`CLAUDE.md` |
| REQ-S06 | cpu_core, device_core, march_records, solver_staggered, solver_transport | VC-S06 | Test | machineOfRecord | - | `tests/test_core_parity.py`<br>`tests/test_core_backend.py` | `docs/reports/phase6_end_to_end.md`<br>`docs/reports/phase6_gate_report.md` |
| REQ-S07 | momentum, solver_staggered, staggered | VAL-001 | Test | ci | - | `tests/test_poiseuille.py` | - |
| REQ-S07 | momentum, solver_staggered, staggered | VAL-002 | Test | ci | - | `tests/test_lid_cavity.py` | - |
| REQ-S07 | momentum, solver_staggered, staggered | VC-S07-I | Inspection | review | - | - | `docs/REVIEW_POLICY.md`<br>`CLAUDE.md` |
| REQ-S08 | multigrid, pressure | VAL-001 | Test | ci | - | `tests/test_poiseuille.py` | - |
| REQ-S08 | multigrid, pressure | VAL-002 | Test | ci | - | `tests/test_lid_cavity.py` | - |
| REQ-S08 | multigrid, pressure | VC-S08 | Test | ci | - | `tests/test_pressure.py::TestConjugateGradient`<br>`tests/test_multigrid.py` | - |
| REQ-S09 | momentum | VAL-001 | Test | ci | - | `tests/test_poiseuille.py` | - |
| REQ-S09 | momentum | VAL-002 | Test | ci | - | `tests/test_lid_cavity.py` | - |
| REQ-S10 | config, solver_staggered | VC-S10 | Test | ci | - | `tests/test_config.py::TestSimConfigInvalidValues::test_alpha_velocity_zero_raises`<br>`tests/test_config.py::TestSimConfigInvalidValues::test_alpha_velocity_too_large_raises`<br>`tests/test_config.py::TestSimConfigInvalidValues::test_alpha_pressure_negative_raises`<br>`tests/test_config.py::TestSimConfigInvalidValues::test_alpha_velocity_at_one_accepted`<br>`tests/test_config.py::TestTurbulenceSection`<br>`tests/test_momentum.py::TestMomentumSweeps` | - |
| REQ-S11 | mesh | VC-S11 | Test | ci | - | `tests/test_mesh.py::TestGeometricClustering`<br>`tests/test_mesh.py::TestInteriorClustering`<br>`tests/test_config.py::TestMeshStretching`<br>`tests/test_config.py::TestMeshBreakpoints` | - |
| REQ-S12 | boundary_staggered | VAL-001 | Test | ci | - | `tests/test_poiseuille.py` | - |
| REQ-S12 | boundary_staggered | VC-S12 | Test | ci | - | `tests/test_boundary_staggered.py::TestNormalImposition`<br>`tests/test_boundary_staggered.py::TestTangentialData` | - |
| REQ-S12.1 | defineTheRoom | VC-S12.1 | Test | ci | - | `tests/test_boundary_registry.py`<br>`tests/test_boundary_concentration.py::test_both_layers_agree_on_which_faces_are_inlets` | - |
| REQ-S13 | solver_staggered | VAL-012 | Test | ci | - | `tests/test_constancy.py` | - |
| REQ-S13 | solver_staggered | VC-S13 | Test | ci | - | `tests/test_solver_staggered.py::TestFaceVelocities`<br>`tests/test_solver_staggered.py::test_val001_40x20_continuity_remeasured_from_the_exposed_faces` | - |
| REQ-S14 | turbulence | VAL-024 | Test | ci | - | `tests/test_line_source.py::TestVal024`<br>`tests/test_line_source.py::TestCriterion`<br>`tests/test_line_source.py::TestReaders`<br>`tests/test_line_source.py::TestReferenceData` | - |
| REQ-S14 | turbulence | VC-S14 | Test | ci | - | `tests/test_decaying_turbulence.py`<br>`tests/test_turbulent_channel.py`<br>`tests/test_coupled_solve.py`<br>`tests/test_viscosity_channel.py`<br>`tests/test_momentum.py::TestViscosityFaceRule`<br>`tests/test_momentum.py::TestStressSource`<br>`tests/test_momentum.py::TestFieldPathAgainstTheProbe`<br>`tests/test_line_source.py::TestVal024` | - |
| REQ-S14 | turbulence | VC-S14-R | Test | machineOfRecord | - | `tests/test_annex20.py`<br>`tests/test_backward_step.py`<br>`tests/test_impinging_jet.py` | `benchmarks/results.jsonl#val017_216x72`<br>`benchmarks/results.jsonl#val019_656x60`<br>`benchmarks/results.jsonl#val020_272x90`<br>`benchmarks/results.jsonl#val018_320x120`<br>`docs/reports/ecr002_val017_annex20.md`<br>`docs/reports/ecr002_val019_backstep.md`<br>`docs/reports/ecr002_val020_impinging_jet.md`<br>`docs/reports/ecr002_step8_product.md` |
| REQ-S15 | solver_staggered, turbulence | VC-S15 | Test | ci | - | `tests/test_coupled_solve.py::TestRefusals::test_a_positivity_error_names_the_outer_iteration`<br>`tests/test_turbulence.py::TestPositivity`<br>`tests/test_decaying_turbulence.py` | - |
| REQ-S16 | solver_staggered, solver_transport | VAL-001 | Test | ci | - | `tests/test_poiseuille.py` | - |
| REQ-S16 | solver_staggered, solver_transport | VAL-002 | Test | ci | - | `tests/test_lid_cavity.py` | - |
| REQ-S16 | solver_staggered, solver_transport | VC-S16 | Test | ci | - | `tests/test_solver_staggered.py::TestEddyViscosity`<br>`tests/test_momentum.py::TestFieldPathLimits` | - |
| REQ-S17 | turbulence | VC-S17 | Test | ci | - | `tests/test_turbulent_channel.py`<br>`tests/test_wall_functions.py`<br>`tests/test_momentum.py::TestObstacleWallStencil`<br>`tests/test_momentum.py::TestObstacleStencilOnEverySide`<br>`tests/test_momentum.py::test_solid_walls_solve_as_the_domain_edges`<br>`tests/test_momentum.py::test_an_obstacle_corner_face_adds_nothing_to_the_deferred_source`<br>`tests/test_momentum.py::TestWallViscosity` | - |
| REQ-S18 | solveTheAirflow | VAL-001 | Test | ci | - | `tests/test_poiseuille.py` | - |
| REQ-S18 | solveTheAirflow | VAL-002 | Test | ci | - | `tests/test_lid_cavity.py` | - |
| REQ-S18 | solveTheAirflow | VC-S18 | Test | ci | - | `tests/test_fixed_flow_outlet.py`<br>`tests/test_fixed_flow_product.py` | - |
| REQ-T01 | carryTheParticles | VAL-003 | Test | ci | - | `tests/test_diffusion.py` | - |
| REQ-T01 | carryTheParticles | VAL-004 | Test | ci | - | `tests/test_advection.py` | - |
| REQ-T01 | carryTheParticles | VC-T13 | Test | ci | - | `tests/test_scalar_scheme.py::TestPiecewiseDiffusivity`<br>`tests/test_solver_transport.py::TestEddyViscosityFaceRule`<br>`tests/test_solver_transport.py::TestEddyViscosityRefusals`<br>`tests/test_solver_transport.py::TestEddyViscosityPositivity`<br>`tests/test_solver_transport.py::TestEddyViscosityNoneAndZero`<br>`tests/test_solver_transport.py::TestEddyViscosityIsADiffusivity` | - |
| REQ-T02 | carryTheParticles | VC-T02 | Test | ci | - | `tests/test_particles.py::TestParticlePhysicsUnit::test_n_classes`<br>`tests/test_config.py::TestSimConfigValid::test_particle_attributes` | - |
| REQ-T03 | carryTheParticles | VAL-005 | Test | ci | - | `tests/test_particles.py::TestSettlingVelocityValidation` | - |
| REQ-T03 | carryTheParticles | VAL-014 | Test | ci | - | `tests/test_sealed_box.py` | - |
| REQ-T03 | carryTheParticles | VC-T03-1 | Test | ci | - | `tests/test_solver_transport.py::TestSettlingAndDeposition` | - |
| REQ-T04 | carryTheParticles | VAL-003 | Test | ci | - | `tests/test_diffusion.py` | - |
| REQ-T04 | carryTheParticles | VAL-006 | Test | ci | - | `tests/test_particles.py::TestDiffusionCoefficientValidation` | - |
| REQ-T05 | carryTheParticles | VAL-007 | Test | ci | - | `tests/test_conservation.py` | - |
| REQ-T05 | carryTheParticles | VC-T05 | Test | ci | - | `tests/test_conservation_budget.py`<br>`tests/test_time_integration.py::TestConservationBudget` | `docs/reports/conservation_budget.md` |
| REQ-T06 | solver_transport | VC-T06 | Test | ci | - | `tests/test_solver_transport.py::TestVExt`<br>`tests/test_solver_transport.py::TestStableDt::test_v_ext_enters_the_bound`<br>`tests/test_solver_transport.py::TestAdvection::test_v_ext_drifts_a_pulse_at_its_velocity` | - |
| REQ-T06 | solver_transport | VC-T06-I | Inspection | review | - | - | `docs/REVIEW_POLICY.md`<br>`CLAUDE.md` |
| REQ-T07 | carryTheParticles | VAL-003 | Test | ci | - | `tests/test_diffusion.py` | - |
| REQ-T08 | carryTheParticles | VAL-004 | Test | ci | - | `tests/test_advection.py` | - |
| REQ-T09 | carryTheParticles | VAL-010 | Test | ci | - | `tests/test_particles.py::TestDepositionVelocityValidation` | - |
| REQ-T09 | carryTheParticles | VAL-025 | Test | ci | - | `tests/test_particles.py::TestLaiNazaroffValidation` | - |
| REQ-T10 | carryTheParticles | VAL-011 | Test | ci | - | `tests/test_particles.py::TestHepaEfficiencyValidation` | - |
| REQ-T11 | carryTheParticles | VAL-012 | Test | ci | - | `tests/test_constancy.py` | - |
| REQ-T12 | carryTheParticles | VAL-004 | Test | ci | - | `tests/test_advection.py` | - |
| REQ-T12 | carryTheParticles | VAL-013 | Test | ci | - | `tests/test_smith_hutton.py` | - |
| REQ-T12 | carryTheParticles | VAL-014 | Test | ci | - | `tests/test_sealed_box.py` | - |
| REQ-T12 | carryTheParticles | VC-T12-2 | Test | ci | - | `tests/test_scalar_scheme.py::TestPositivity`<br>`tests/test_scalar_scheme.py::TestConjugateGradient::test_the_transport_solver_asks_for_jacobi`<br>`tests/test_solver_transport.py::TestSettlingAndDeposition::test_the_deposition_sink_is_implicit_so_a_thin_cell_cannot_go_negative` | - |
| REQ-T13 | carryTheParticles | VAL-007 | Test | ci | - | `tests/test_conservation.py` | - |
| REQ-T13 | carryTheParticles | VAL-012 | Test | ci | - | `tests/test_constancy.py` | - |
| REQ-T13 | carryTheParticles | VAL-013 | Test | ci | - | `tests/test_smith_hutton.py` | - |
| REQ-T13 | carryTheParticles | VC-T13 | Test | ci | - | `tests/test_scalar_scheme.py::TestPiecewiseDiffusivity`<br>`tests/test_solver_transport.py::TestEddyViscosityFaceRule`<br>`tests/test_solver_transport.py::TestEddyViscosityRefusals`<br>`tests/test_solver_transport.py::TestEddyViscosityPositivity`<br>`tests/test_solver_transport.py::TestEddyViscosityNoneAndZero`<br>`tests/test_solver_transport.py::TestEddyViscosityIsADiffusivity` | - |
| REQ-T14 | carryTheParticles | VAL-024 | Test | ci | - | `tests/test_line_source.py::TestVal024`<br>`tests/test_line_source.py::TestCriterion`<br>`tests/test_line_source.py::TestReaders`<br>`tests/test_line_source.py::TestReferenceData` | - |
| REQ-T14 | carryTheParticles | VAL-024-R | Test | machineOfRecord | - | `tests/test_line_source.py::TestHarnessRow` | `benchmarks/results.jsonl#val024_280x50`<br>`benchmarks/results.jsonl#val024_560x100`<br>`docs/reports/phase5_alert_system_report.md` |
| REQ-T15 | carryTheParticles | VC-D14-1 | Test | ci | - | `tests/test_solver_transport.py::TestVents`<br>`tests/test_solver_transport.py::test_the_budget_books_every_vent_orientation_in_and_out`<br>`tests/test_solver_transport.py::TestVentConditionRefusals`<br>`tests/test_solver_transport.py::TestStretchedRecirculation`<br>`tests/test_boundary_concentration.py::TestVents`<br>`tests/test_scalar_scheme.py::test_a_vent_face_carries_the_inflow_in_and_the_room_cell_out` | - |
| REQ-T16 | runAScenario | VC-D14-2 | Test | ci | - | `tests/test_time_integration.py::TestDoor::test_the_hand_over_carries_the_fields_and_budgets_unchanged`<br>`tests/test_time_integration.py::TestDoor::test_two_states_solved_the_second_warm_and_reused` | - |
| REQ-T17 | runAScenario | VC-D14-3 | Test | ci | - | `tests/test_time_integration.py::TestTransportOnly::test_the_source_enters_the_source_slot_for_its_duration`<br>`tests/test_solver_transport.py::TestSources` | - |
| REQ-T18 | recordAndPresent | VC-D14-4 | Test | ci | - | `tests/test_time_integration.py::TestCleanOut::test_frames_and_budgets`<br>`tests/test_time_integration.py::TestTransportOnly::test_end_to_end_on_the_kept_state`<br>`tests/test_time_integration.py::TestTransportOnly::test_a_run_without_sensors_writes_its_frames_and_no_readings`<br>`tests/test_alert_latency.py::TestScenarioRun::test_the_series_has_every_step_and_the_monitor_saw_each`<br>`tests/test_io_manager.py::TestFrames::test_sensor_readings_are_appended_and_read_back` | - |
| REQ-T19 | runAScenario | VC-D14-5 | Test | ci | - | `tests/test_time_integration.py::TestRestart`<br>`tests/test_io_manager.py::TestMarchRestart`<br>`tests/test_io_manager.py::TestCheckpoints::test_the_march_checkpoint_is_what_was_written` | - |
| REQ-T20 | recordAndPresent | VC-D14-6 | Test | ci | - | `tests/test_io_manager.py::TestCrashSafety`<br>`tests/test_io_manager.py::TestCheckpoints::test_the_two_checkpoints_keep_each_other` | - |
| REQ-T21 | runAScenario | VC-D14-7 | Test | ci | - | `tests/test_io_manager.py::TestRestartRefusals`<br>`tests/test_io_manager.py::TestRestartHash` | - |
| REQ-T22 | recordAndPresent | VC-D14-8 | Test | ci | - | `tests/test_io_manager.py::TestFrames::test_discard_after_keeps_what_the_checkpoint_covers`<br>`tests/test_io_manager.py::TestSweepCounts::test_discard_after_trims_the_counts_with_the_readings`<br>`tests/test_io_manager.py::TestSweepCounts::test_discard_march_drops_the_counts`<br>`tests/test_io_manager.py::TestAlerts::test_the_discards`<br>`tests/test_io_manager.py::TestArrival::test_the_discards`<br>`tests/test_io_manager.py::TestRecovery::test_discards_leave_it_alone` | - |
| REQ-T23 | runAScenario | VC-D14-9 | Test | ci | - | `tests/test_time_integration.py::TestRecoveryTracker`<br>`tests/test_time_integration.py::TestCleanOut`<br>`tests/test_io_manager.py::TestRecovery` | - |
| REQ-T24 | io_manager | VC-D18-1 | Test | ci | - | `tests/test_io_manager.py::TestSweepCounts`<br>`tests/test_time_integration.py::TestSweepCounts` | - |
| REQ-U01 | supportDecisions | VC-U01 | Inspection | review | - | - | `docs/reports/probe113/records/browser_file.json`<br>`docs/reports/probe113/default_state.png` |
| REQ-U01 | supportDecisions | VC-U01-P | Test | machineOfRecord | - | `tests/test_decision_page.py::TestAVisitorsPage[product]`<br>`tests/test_site_figures.py::TestTheCommittedFigures`<br>`tests/test_site_data.py::test_a_rooms_file_unpacks_to_its_records_and_run` | `docs/reports/phase7_site_assets.md` |
| REQ-U01 | supportDecisions | VC-U01-T | Test | ci | - | `tests/test_decision_page.py::TestAVisitorsPage[trial]`<br>`tests/test_decision_page.py::TestTheWording`<br>`tests/test_site_figures.py::TestTheParts`<br>`tests/test_site_data.py::TestTheRecordsFields`<br>`tests/test_site_data.py::TestTheFlowsFields`<br>`tests/test_site_data.py::TestTheDrawing`<br>`tests/test_site_data.py::test_the_check_refuses_a_file_that_differs` | - |
| REQ-U02 | supportDecisions | VC-U02 | Inspection | review | - | - | `docs/reports/probe113/default_state.png` |
| REQ-U02 | supportDecisions | VC-U02-T | Test | ci | - | `tests/test_decision_page.py::TestAVisitorsPage::test_the_strip_and_the_three_limits_show_at_load[trial]`<br>`tests/test_decision_page.py::TestAVisitorsPage::test_the_strip_follows_a_change[trial]` | - |
| REQ-U03 | supportDecisions | VC-U03-P | Test | machineOfRecord | - | `tests/test_decision_page.py::TestWhatThePageShows[product]`<br>`tests/test_decision_page.py::TestSizesOutsideTheRecords[product]`<br>`tests/test_decision_page.py::TestNoAnswerFromAnInputItCannotUse[product]`<br>`tests/test_decision_page.py::TestTracingBelowTheRecords[product]`<br>`tests/test_decision_page.py::TestFiredSensorsNeedTimes[product]`<br>`tests/test_decision_page.py::TestTheEdgesOfTheRules[product]`<br>`tests/test_decision_page.py::TestTheWindow[product]` | `docs/reports/phase7_decision_page.md` |
| REQ-U03 | supportDecisions | VC-U03-T | Test | ci | - | `tests/test_decision_page.py::TestWhatThePageShows[trial]`<br>`tests/test_decision_page.py::TestSizesOutsideTheRecords[trial]`<br>`tests/test_decision_page.py::TestNoAnswerFromAnInputItCannotUse[trial]`<br>`tests/test_decision_page.py::TestTracingBelowTheRecords[trial]`<br>`tests/test_decision_page.py::TestFiredSensorsNeedTimes[trial]`<br>`tests/test_decision_page.py::TestTheEdgesOfTheRules[trial]`<br>`tests/test_decision_page.py::TestTheWindow[trial]`<br>`tests/test_decision_page.py::TestParity::test_every_answer_is_the_references`<br>`tests/test_site_figures.py::TestTheCommittedFigures::test_the_clean_times_hold_their_summary` | - |
| REQ-U04 | supportDecisions | VC-U04 | Demonstration | review | - | - | `docs/reports/probe113/records/browser_file.json`<br>`docs/reports/probe113/records/browser_served.json` |
| REQ-U05 | supportDecisions | VC-U05-P | Test | machineOfRecord | - | `tests/test_decision_page.py::TestTheShareOfAChosenLayout[product]` | `docs/reports/bench_fix.md` |
| REQ-U05 | supportDecisions | VC-U05-R | Inspection | review | - | - | `README.md`<br>`docs/reports/bench_fix.md` |
| REQ-U05 | supportDecisions | VC-U05-T | Test | ci | - | `tests/test_decision_page.py::TestTheShareOfAChosenLayout[trial]`<br>`tests/test_decision_page.py::TestTheShareOfAChosenLayout::test_the_share_belongs_to_its_own_records` | - |
| REQ-V01 | recordAndPresent | VC-V01 | Inspection | review | - | - | `docs/reports/phase7_visualize.md` |
| REQ-V02 | recordAndPresent | VC-V02 | Inspection | review | - | - | `docs/reports/phase7_visualize.md`<br>`docs/reports/phase7_deposition.png` |
| REQ-V03 | recordAndPresent | VC-V03 | Inspection | review | - | - | `docs/reports/phase7_visualize.md` |
| REQ-V03 | recordAndPresent | VC-V03-T | Test | ci | - | `tests/test_visualize.py::TestChannel` | - |
| REQ-V04 | recordAndPresent | VC-V04 | Test | ci | - | `tests/test_io_manager.py::TestConvergenceRecord`<br>`tests/test_time_integration.py::TestConvergenceOnRecord`<br>`tests/test_io_manager.py::TestTheStopRequired`<br>`tests/test_time_integration.py::TestAStateTheRuleDidNotStopIsRefused`<br>`tests/test_decision_page.py::TestTheFlowOnRecord::test_the_batch_names_the_flow_its_runs_read`<br>`tests/test_decision_page.py::TestTheFlowOnRecord::test_records_without_a_converged_flow_are_refused`<br>`tests/test_view_field.py::test_a_field_its_rule_did_not_stop_is_labelled`<br>`tests/test_self_convergence.py::test_the_map_of_an_unconverged_solve_says_so` | - |
| REQ-V04 | recordAndPresent | VC-V04-D | Demonstration | review | - | - | `docs/reports/model_slice_flow.md`<br>`docs/reports/probe117/records/device_v04.json`<br>`docs/reports/probe118/records/device_commit.json` |
| REQ-V04 | recordAndPresent | VC-V04-M | Test | machineOfRecord | - | `tests/test_time_integration.py::TestConvergenceOnRecordOnTheCore` | `docs/reports/model_slice_flow.md`<br>`docs/reports/probe118/records/plants_a_core.json` |
| OBL-A01-1 | watchTheSensors | VC-A01-1 | Test | ci | - | `tests/test_alert_latency.py::TestPlantedSeries`<br>`tests/test_monitor.py::TestUpdate` | - |
| OBL-A01-2 | watchTheSensors | VC-A01-2 | Test | ci | - | `tests/test_monitor.py::TestUpdateFromReadings`<br>`tests/test_monitor.py::TestUpdateFromChunk` | - |
| OBL-A02-1 | watchTheSensors | VC-A02-1 | Test | ci | - | `tests/test_time_integration.py::TestSensorsAndInputs::test_a_sensor_on_a_face_reads_the_cell_below_and_left_of_it`<br>`tests/test_time_integration.py::TestSensorsAndInputs::test_a_face_that_rounds_below_its_sensor_is_still_the_sensors_face`<br>`tests/test_time_integration.py::TestSensorsAndInputs::test_a_sensor_in_a_solid_cell_is_refused`<br>`tests/test_monitor.py::TestConstruction::test_each_sensor_reads_the_cell_of_sensor_cells` | - |
| OBL-A03-1 | runAScenario, watchTheSensors | VC-A03-1 | Test | ci | - | `tests/test_cumulative_counting.py::TestChannels`<br>`tests/test_cumulative_counting.py::TestMonitorOnTheSum`<br>`tests/test_cumulative_counting.py::TestMapsAndRecoveryOnTheSum` | - |
| OBL-A03-2 | recordAndPresent, watchTheSensors | VC-A03-2 | Test | ci | - | `tests/test_io_manager.py::TestCountingMarks`<br>`tests/test_cumulative_counting.py::TestRecords`<br>`tests/test_time_integration.py::TestArrivalMaps::test_a_per_class_checkpoint_refuses_the_restart` | - |
| OBL-A03-3 | supportDecisions | VC-A03-3 | Test | ci | - | `tests/test_cumulative_counting.py::TestRecords`<br>`tests/test_placement.py::TestRank::test_layouts_scored_over_two_countings_are_not_ranked`<br>`tests/test_placement.py::TestAddAllClear::test_detection_and_all_clear_units_of_two_countings_are_refused` | - |
| OBL-A04-1 | watchTheSensors | VC-A04-1 | Test | ci | - | `tests/test_monitor.py::TestLatencies`<br>`tests/test_monitor.py::TestArrivalTracker::test_the_maps_and_the_monitor_agree_at_the_sensors_to_the_step`<br>`tests/test_time_integration.py::TestArrivalMaps::test_the_sensors_latencies_from_the_map_equal_the_monitors` | - |
| OBL-A04-2 | watchTheSensors | VC-A04-2 | Test | ci | - | `tests/test_monitor.py::TestContaminatingEvents` | - |
| OBL-A04-3 | runAScenario, watchTheSensors | VC-A04-3 | Test | ci | - | `tests/test_time_integration.py::TestArrivalMaps::test_the_maps_are_the_rule_on_every_steps_fields`<br>`tests/test_time_integration.py::TestArrivalMaps::test_a_restart_across_a_partly_filled_map_is_the_uninterrupted_run`<br>`tests/test_time_integration.py::TestArrivalMaps::test_a_restart_rewrites_the_maps_from_its_checkpoint_at_once`<br>`tests/test_time_integration.py::TestArrivalMaps::test_every_run_has_maps_and_no_sensors_no_latencies`<br>`tests/test_monitor.py::TestArrivalTracker::test_a_restored_tracker_continues_bitwise` | - |
| OBL-A05-1 | supportDecisions | VC-A05-1 | Test | ci | - | `tests/test_placement.py::TestArrivalFromFrames`<br>`tests/test_placement.py::TestArrivalFromRun` | - |
| OBL-A05-2 | supportDecisions | VC-A05-2 | Test | ci | - | `tests/test_placement.py::TestLatencyAndUnits` | - |
| OBL-A05-3 | supportDecisions | VC-A05-3 | Test | ci | - | `tests/test_placement.py::TestScore`<br>`tests/test_placement.py::TestSearch` | - |
| OBL-A05-4 | supportDecisions | VC-A05-4 | Test | ci | - | `tests/test_placement.py::TestRank` | - |
| OBL-A05-5 | supportDecisions | VC-A05-5 | Test | ci | - | `tests/test_placement.py::TestCandidates`<br>`tests/test_placement.py::TestCandidatesOverScenarios` | - |
| OBL-A05-6 | supportDecisions | VC-A05-6 | Test | ci | - | `tests/test_placement.py::TestFlowSwitch` | - |
| OBL-A06-1 | runAScenario, watchTheSensors | VC-A06-1 | Test | ci | - | `tests/test_alert_latency.py::TestScenarioRun::test_the_fields_are_read_only_and_unchanged_across_every_update`<br>`tests/test_alert_latency.py::TestPlantedSeries::test_a_writeable_field_is_left_bitwise_as_it_was`<br>`tests/test_monitor.py::TestArrivalTracker::test_update_leaves_a_writeable_field_bitwise_as_it_was` | - |
| OBL-A07-1 | supportDecisions | VC-A07-1 | Test | ci | - | `tests/test_placement.py::TestClearTimes`<br>`tests/test_placement.py::TestScenarioEnd`<br>`tests/test_placement.py::TestClearUnitsFromRuns` | - |
| OBL-A07-2 | supportDecisions | VC-A07-2 | Test | ci | - | `tests/test_placement.py::TestClearScore` | - |
| OBL-A07-3 | supportDecisions | VC-A07-3 | Test | ci | - | `tests/test_placement.py::TestAddAllClear` | - |
| OBL-C01-1 | defineTheRoom | VC-C01-1 | Test | ci | - | `tests/test_config.py::TestPressureKeys::test_solver_keys_is_the_one_ordered_list`<br>`tests/test_config.py::TestMomentumSweepsKey::test_it_is_a_solver_key_after_the_required_ones`<br>`tests/test_config.py::TestCheckpointIntervalKey::test_it_is_the_last_solver_key`<br>`tests/test_benchmark.py::test_every_solver_key_is_recorded_from_the_one_list` | - |
| OBL-C01-2 | defineTheRoom | VC-C01-2 | Inspection | review | - | - | `docs/REVIEW_POLICY.md`<br>`CLAUDE.md` |
| OBL-C01-3 | defineTheRoom | VC-C01-3 | Inspection | review | - | - | `docs/REVIEW_POLICY.md`<br>`CLAUDE.md` |
| OBL-C01-4 | defineTheRoom | VC-C01-4 | Test | ci | - | `tests/test_config.py::TestMergedMapping` | - |
| OBL-C02-1 | defineTheRoom | VC-C02-1 | Test | ci | - | `tests/test_config.py::TestStoppingRuleKeys::test_an_unknown_solver_key_is_rejected`<br>`tests/test_config.py::TestPressureKeys::test_the_retired_pressure_tol_is_refused_naming_the_new_key`<br>`tests/test_config.py::TestTransportSection::test_unknown_key_and_non_mapping_are_rejected`<br>`tests/test_config.py::TestTurbulenceSection::test_unknown_key_and_non_mapping_are_rejected`<br>`tests/test_config.py::TestSegmentRules::test_an_unknown_segment_key_raises_naming_the_segment`<br>`tests/test_config.py::TestMeshStretching::test_unknown_axis_or_key_raises`<br>`tests/test_config.py::TestScenarioInheritance::test_an_unknown_scenario_key_is_refused`<br>`tests/test_config.py::TestScenarioEvents::test_an_unknown_event_key_is_refused`<br>`tests/test_config.py::TestTransientSection::test_a_bad_key_is_refused`<br>`tests/test_config.py::TestVents::test_an_unknown_key_on_a_vent_is_refused`<br>`tests/test_config.py::TestPlacementSection::test_a_bad_section_is_refused_by_name`<br>`tests/test_config.py::TestUnknownKeysInEverySection` | - |
| OBL-C02-2 | defineTheRoom | VC-C02-2 | Test | ci | - | `tests/test_config.py::TestSimConfigMissingSections`<br>`tests/test_config.py::TestSimConfigMissingKeys`<br>`tests/test_config.py::TestSimConfigInvalidValues`<br>`tests/test_config.py::TestFiniteNumbers`<br>`tests/test_config.py::TestSectionShapeGuards`<br>`tests/test_config.py::TestObstacleBoundsInY`<br>`tests/test_config.py::TestFromDict::test_validates_like_the_file_constructor` | - |
| OBL-C02-3 | defineTheRoom | VC-C02-3 | Test | ci | - | `tests/test_config.py::TestSegmentKeys`<br>`tests/test_config.py::TestSegmentRules` | - |
| OBL-C02-4 | defineTheRoom | VC-C02-4 | Test | ci | - | `tests/test_fixed_flow_outlet.py::TestConfiguration`<br>`tests/test_config.py::TestBalanceWithComponentInlets`<br>`tests/test_config.py::TestVents::test_a_closed_box_of_equal_stated_flows_loads_and_an_unequal_one_is_refused` | - |
| OBL-C02-5 | defineTheRoom | VC-C02-5 | Test | ci | - | `tests/test_config.py::TestVents` | - |
| OBL-C02-6 | defineTheRoom | VC-C02-6 | Test | ci | - | `tests/test_config.py::TestMeshStretching`<br>`tests/test_config.py::TestMeshBreakpoints`<br>`tests/test_config.py::TestMeshSectionFallbacks`<br>`tests/test_config.py::TestSegmentWidths` | - |
| OBL-C02-7 | defineTheRoom | VC-C02-7 | Test | ci | - | `tests/test_config.py::TestPressureKeys`<br>`tests/test_config.py::TestStoppingRuleKeys`<br>`tests/test_config.py::TestMomentumSweepsKey`<br>`tests/test_config.py::TestCheckpointIntervalKey` | - |
| OBL-C02-8 | defineTheRoom | VC-C02-8 | Test | ci | - | `tests/test_config.py::TestTransportSection` | - |
| OBL-C02-9 | defineTheRoom | VC-C02-9 | Test | ci | - | `tests/test_config.py::TestTurbulenceSection`<br>`tests/test_config.py::TestInletTurbulenceKeys` | - |
| OBL-C02-10 | defineTheRoom | VC-C02-10 | Test | ci | - | `tests/test_config.py::TestTransientSection` | - |
| OBL-C02-11 | defineTheRoom | VC-C02-11 | Test | ci | - | `tests/test_config.py::TestScenarioIntervalsLoad`<br>`tests/test_config.py::TestScenarioEvents`<br>`tests/test_config.py::TestScenarioReplace`<br>`tests/test_config.py::TestScenarioSet`<br>`tests/test_config.py::TestScenarioSource`<br>`tests/test_config.py::TestScenarioInitial`<br>`tests/test_config.py::TestScenarioHoldTime` | - |
| OBL-C02-12 | defineTheRoom | VC-C02-12 | Test | ci | - | `tests/test_monitor.py::TestIsoClass`<br>`tests/test_config.py::TestClassThresholdsKeys` | - |
| OBL-C02-13 | defineTheRoom | VC-C02-13 | Test | ci | - | `tests/test_config.py::TestPlacementSection` | - |
| OBL-C02-14 | defineTheRoom | VC-C02-14 | Test | ci | - | `tests/test_config.py::TestBackendKey::test_absent_is_the_reference_and_reference_is_read`<br>`tests/test_config.py::TestBackendKey::test_another_value_is_refused`<br>`tests/test_config.py::TestBackendKey::test_core_loads_where_its_module_does_not_import`<br>`tests/test_config.py::TestBackendKey::test_core_is_refused_where_it_is_built_and_its_module_does_not_import`<br>`tests/test_config.py::TestBackendKey::test_core_is_refused_with_a_transient_section`<br>`tests/test_config.py::TestBackendKey::test_a_case_copy_names_its_backend_and_is_checked`<br>`tests/test_config.py::TestBackendKey::test_a_copy_writes_its_backend_into_its_mapping`<br>`tests/test_config.py::TestBackendKey::test_a_scenario_copy_names_its_backend_in_every_interval`<br>`tests/test_config.py::TestCudaBackend` | - |
| OBL-C03-1 | defineTheRoom | VC-C03-1 | Test | ci | - | `tests/test_config.py::TestScenarioInheritance`<br>`tests/test_config.py::test_the_reference_scenarios_extend_the_default_room` | - |
| OBL-C03-2 | defineTheRoom | VC-C03-2 | Test | ci | - | `tests/test_config.py::TestScenarioEvents::test_back_to_back_events_meet_whatever_the_rounding`<br>`tests/test_config.py::TestScenarioEvents::test_events_on_two_segments_leave_no_sliver_interval`<br>`tests/test_config.py::TestScenarioEvents::test_an_end_within_the_tolerance_of_t_end_loads`<br>`tests/test_config.py::TestScenarioEvents::test_two_times_within_one_part_in_a_billion_of_t_end_are_one_instant`<br>`tests/test_config.py::TestScenarioReplace::test_the_replacements_take_the_segments_place`<br>`tests/test_config.py::TestScenarioReplace::test_an_empty_replacement_removes_the_segment`<br>`tests/test_config.py::TestScenarioSet::test_the_keys_merge_over_the_segments`<br>`tests/test_scenarios.py::TestIntervals::test_activation_at_the_start_and_expiry_at_the_end`<br>`tests/test_scenarios.py::TestIntervals::test_the_intervals_cover_the_run_without_gaps` | - |
| OBL-C04-1 | defineTheRoom | VC-C04-1 | Inspection | review | - | - | `docs/REVIEW_POLICY.md`<br>`CLAUDE.md` |
| OBL-N01-1 | time_integration | VC-N01-1 | Test | ci | - | `tests/test_time_integration.py::TestPlan`<br>`tests/test_time_integration.py::TestDoor::test_every_interval_is_divided_and_every_switch_is_a_step` | - |
| OBL-N03-1 | cpu_core | VC-N03-1 | Test | machineOfRecord | - | `tests/test_core_parity.py` | `docs/reports/phase6_gate_report.md` |
| OBL-N03-2 | cpu_core | VC-N03-2 | Test | machineOfRecord | - | `tests/test_core_parity.py`<br>`tests/test_core_march.py`<br>`tests/test_core_momentum.py`<br>`tests/test_core_pressure.py`<br>`tests/test_core_turbulence.py`<br>`tests/test_core_flow.py` | `docs/reports/phase6_gate_report.md` |
| OBL-N03-3 | core_backend, cpu_core | VC-N03-3 | Test | machineOfRecord | - | `tests/test_core_parity.py`<br>`tests/test_core_march.py`<br>`tests/test_core_pressure.py`<br>`tests/test_core_turbulence.py`<br>`tests/test_core_backend.py` | `docs/reports/phase6_gate_report.md` |
| OBL-N03-4 | core_backend, cpu_core | VC-N03-4 | Test | machineOfRecord | - | `tests/test_core_momentum.py`<br>`tests/test_core_pressure.py`<br>`tests/test_core_turbulence.py`<br>`tests/test_core_flow.py` | `docs/reports/phase6_gate_report.md` |
| OBL-N03-5 | cpu_core, device_core | VC-N03-5 | Test | machineOfRecord | - | `tests/test_core_turbulence.py`<br>`tests/test_core_cuda_turbulence.py` | `docs/reports/phase6_gate_report.md`<br>`docs/reports/phase6_device_elementary.md` |
| OBL-N03-6 | device_core | VC-N03-6 | Test | machineOfRecord | - | `tests/test_core_cuda_transport.py`<br>`tests/test_core_cuda_march.py`<br>`tests/test_core_cuda_momentum.py`<br>`tests/test_core_cuda_pressure.py`<br>`tests/test_core_cuda_turbulence.py`<br>`tests/test_core_cuda_flow.py` | `docs/reports/phase6_gate_report.md`<br>`docs/reports/phase6_device_flow.md` |
| OBL-N03-7 | cpu_core, device_core | VC-N03-7 | Test | machineOfRecord | - | `tests/test_compare_runs.py` | `docs/reports/phase6_end_to_end.md`<br>`docs/reports/phase6_gate_report.md` |
| OBL-N04-1 | momentum | VC-N04-1 | Test | ci | - | `tests/test_momentum.py::TestTransientTerm` | - |
| OBL-N04-2 | solver_staggered | VC-N04-2 | Test | ci | - | `tests/test_transient.py::TestArguments`<br>`tests/test_transient.py::TestSteps`<br>`tests/test_transient.py::TestBoundaries`<br>`tests/test_transient.py::TestResume`<br>`tests/test_transient.py::TestFixedPoint` | - |
| OBL-N04-3 | forces | VC-N04-3 | Test | ci | - | `tests/test_forces.py::TestByHand`<br>`tests/test_forces.py::TestSteadyFlows`<br>`tests/test_forces.py::TestStrouhal`<br>`tests/test_forces.py::TestStrouhalEdges` | - |
| OBL-S01-1 | solveTheAirflow | VC-S01-1 | Test | ci | - | `tests/test_solver_staggered.py::TestStoppingRule`<br>`tests/test_solver_staggered.py::TestCappedCorrections` | - |
| OBL-S01-2 | solveTheAirflow | VC-S01-2 | Test | ci | - | `tests/test_stopping.py::test_estimate_is_step_rho_over_one_minus_rho`<br>`tests/test_stopping.py::test_no_estimate_one_short_of_the_window_and_one_at_exactly_the_window`<br>`tests/test_stopping.py::test_a_stall_never_converges`<br>`tests/test_stopping.py::test_continuity_decides_once_the_estimate_is_met`<br>`tests/test_stopping.py::test_summed_imbalance_decides_once_the_estimate_and_worst_cell_are_met`<br>`tests/test_stopping.py::test_signed_domain_sum_decides_once_the_other_three_are_met`<br>`tests/test_stopping.py::test_condition_e_holds_the_stop_until_the_viscosity_settles` | - |
| OBL-S01-3 | solveTheAirflow | VC-S01-3 | Test | ci | - | `tests/test_stopping.py::test_the_version_is_the_rules`<br>`tests/test_stopping.py::test_a_restored_window_answers_as_the_rule_it_came_from`<br>`tests/test_stopping.py::test_a_window_that_cannot_have_come_from_a_rule_is_refused`<br>`tests/test_stopping.py::test_iteration_state_has_its_seven_fields_in_order`<br>`tests/test_solver_staggered.py::TestStoppingRule::test_rule_version_names_the_rule_the_configuration_stops_by` | - |
| OBL-S04-1 | solveTheAirflow | VC-S04-1 | Test | ci | - | `tests/test_pressure.py::TestMassImbalance`<br>`tests/test_pressure.py::TestCorrection` | - |
| OBL-S05-1 | solver_staggered | VC-S05-1 | Test | ci | - | `tests/test_solver_staggered.py::TestContract`<br>`tests/test_solver_staggered.py::TestReferenceVelocity` | - |
| OBL-S05-2 | solver_staggered | VC-S05-2 | Test | ci | - | `tests/test_warm_start.py::TestFlowState`<br>`tests/test_warm_start.py::TestSteadyCheckpoint`<br>`tests/test_warm_start.py::TestTheSolveState`<br>`tests/test_warm_start.py::TestWarmStart`<br>`tests/test_warm_start.py::TestResume`<br>`tests/test_warm_start.py::TestPeriodicCheckpoint` | - |
| OBL-S06-1 | device_lock | VC-S06-1 | Test | ci | - | `tests/test_device_safeguards.py::TestTheLock::test_a_second_process_waits_for_the_lock_then_runs`<br>`tests/test_device_safeguards.py::TestTheLock::test_a_lock_is_freed_when_its_holder_is_killed`<br>`tests/test_device_safeguards.py::TestTheLock::test_an_unheld_lock_has_no_file_to_hand_on`<br>`tests/test_device_safeguards.py::TestTheLock::test_a_held_lock_is_not_taken_twice_nor_an_unheld_one_released`<br>`tests/test_device_safeguards.py::TestTheLock::test_a_holder_whose_file_cannot_be_read_is_unknown`<br>`tests/test_device_safeguards.py::TestTheLock::test_a_lock_handed_to_a_child_is_held_through_its_file`<br>`tests/test_device_safeguards.py::TestTheInheritedFile::test_a_descriptor_of_another_file_is_refused`<br>`tests/test_device_safeguards.py::TestTheInheritedFile::test_a_descriptor_where_the_lock_file_is_gone_is_refused`<br>`tests/test_device_safeguards.py::TestTheInheritedFile::test_a_descriptor_that_is_not_open_is_refused`<br>`tests/test_device_safeguards.py::TestTheInheritedFile::test_the_lock_files_descriptor_is_taken_where_nobody_else_holds_it`<br>`tests/test_device_safeguards.py::TestTheInheritedFile::test_the_lock_file_held_by_another_process_is_refused`<br>`tests/test_device_safeguards.py::TestTheOrder` | - |
| OBL-S06-2 | core_backend | VC-S06-2 | Test | machineOfRecord | - | `tests/test_core_backend.py`<br>`tests/test_config.py` | `docs/reports/phase6_backend.md` |
| OBL-S06-3 | core_backend | VC-S06-3 | Test | machineOfRecord | - | `tests/test_core_backend.py` | `docs/reports/phase6_backend.md`<br>`docs/reports/phase6_gate_report.md` |
| OBL-S06-4 | core_backend, cpu_core | VC-S06-4 | Test | machineOfRecord | - | `tests/test_core_march.py` | `docs/reports/phase6_march.md` |
| OBL-S06-5 | core_backend, device_core | VC-S06-5 | Test | machineOfRecord | - | `tests/test_core_backend.py` | `docs/reports/phase6_gate_report.md` |
| OBL-S06-6 | run_scenario | VC-S06-6 | Test | machineOfRecord | - | `tests/test_device_safeguards.py::TestTheResume`<br>`tests/test_device_safeguards.py::test_an_error_that_is_not_the_devices_has_no_number_and_no_place`<br>`tests/test_device_safeguards.py::test_the_resume_record_round_trips_and_is_refused_where_not_json` | `docs/reports/phase6_host_work.md` |
| OBL-S06-7 | run_scenario | VC-S06-7 | Test | ci | - | `tests/test_run_scenario_interrupt.py::TestTheInterrupt`<br>`tests/test_run_scenario_interrupt.py::TestTheChildEndsWithItsParent`<br>`tests/test_run_scenario_interrupt.py::test_a_child_not_started_by_the_runner_makes_no_request`<br>`tests/test_run_scenario_interrupt.py::test_a_parent_that_is_not_a_process_id_is_refused`<br>`tests/test_run_scenario_interrupt.py::test_a_grace_period_that_is_not_a_time_is_refused`<br>`tests/test_run_scenario_interrupt.py::test_the_grace_period_is_thirty_seconds_unless_switched` | - |
| OBL-S07-1 | staggered | VC-S07-1 | Test | ci | - | `tests/test_staggered.py::TestShapesAndAllocation` | - |
| OBL-S07-2 | staggered | VC-S07-2 | Test | ci | - | `tests/test_staggered.py::TestFaceToCenterAveraging` | - |
| OBL-S08-1 | pressure | VC-S08-1 | Test | ci | - | `tests/test_pressure.py::TestConjugateGradient` | - |
| OBL-S08-2 | pressure | VC-S08-2 | Test | ci | - | `tests/test_pressure.py::TestPinCell`<br>`tests/test_pressure.py::TestOutletRowsOnAOneCellAxis`<br>`tests/test_pressure.py::TestCoefficients` | - |
| OBL-S08-3 | pressure | VC-S08-3 | Test | ci | - | `tests/test_pressure.py::TestCorrection`<br>`tests/test_stopping_probe.py` | - |
| OBL-S08-4 | multigrid | VC-S08-4 | Test | ci | - | `tests/test_multigrid.py::TestCoarseOperator`<br>`tests/test_multigrid.py::TestCycle` | - |
| OBL-S08-5 | multigrid | VC-S08-5 | Test | ci | - | `tests/test_multigrid.py::TestPreconditionerChoice`<br>`tests/test_multigrid.py::TestMultigridSolve` | - |
| OBL-S09-1 | momentum | VC-S09-1 | Test | ci | - | `tests/test_momentum.py::TestPrediction`<br>`tests/test_momentum.py::TestCoefficients` | - |
| OBL-S09-2 | momentum | VC-S09-2 | Test | ci | - | `tests/test_momentum.py::TestQuickFaceValues` | - |
| OBL-S09-3 | momentum | VC-S09-3 | Test | ci | - | `tests/test_momentum.py::TestMomentumSweeps` | - |
| OBL-S11-1 | mesh | VC-S11-1 | Test | ci | - | `tests/test_mesh.py::TestMeshGeometry`<br>`tests/test_mesh.py::TestGeometricClustering::test_closes_on_the_domain_length_exactly`<br>`tests/test_mesh.py::TestGeometricClustering::test_centers_are_face_midpoints`<br>`tests/test_mesh.py::TestGeometricClustering::test_face_distances_convention`<br>`tests/test_mesh.py::TestInteriorClustering::test_centres_are_midpoints_and_the_stencil_lengths_follow` | - |
| OBL-S11-2 | mesh | VC-S11-2 | Test | ci | - | `tests/test_mesh.py::TestUniformArraysArePreserved`<br>`tests/test_mesh.py::TestGeometricClustering`<br>`tests/test_mesh.py::TestWallSpacingRefusals`<br>`tests/test_mesh.py::TestInteriorClustering` | - |
| OBL-S12-1 | boundary_staggered | VC-S12-1 | Test | ci | - | `tests/test_boundary_staggered.py::TestNormalImposition` | - |
| OBL-S12-2 | boundary_staggered | VC-S12-2 | Test | ci | - | `tests/test_boundary_staggered.py::TestTangentialData`<br>`tests/test_boundary_staggered.py::TestPressureOutletData` | - |
| OBL-S12-3 | boundary_staggered | VC-S12-3 | Test | ci | - | `tests/test_boundary_staggered.py::TestFluxAndScales`<br>`tests/test_boundary_staggered.py::TestSeededCases` | - |
| OBL-S12-4 | boundary_staggered | VC-S12-4 | Test | ci | - | `tests/test_boundary_staggered.py::TestVents`<br>`tests/test_boundary_staggered.py::TestVentOrientations` | - |
| OBL-S12-5 | momentum | VC-S12-5 | Test | ci | - | `tests/test_momentum.py::TestVents`<br>`tests/test_pressure.py::TestVents`<br>`tests/test_solver_staggered.py::TestVents` | - |
| OBL-S12.1-1 | carryTheParticles | VC-S12.1-1 | Test | ci | - | `tests/test_boundary_concentration.py::test_both_layers_agree_on_which_faces_are_inlets`<br>`tests/test_boundary_concentration.py::test_the_cavity_lid_is_a_ceiling_to_the_scalar_layer` | - |
| OBL-S12.1-2 | defineTheRoom | VC-S12.1-2 | Test | ci | - | `tests/test_boundary_registry.py::TestCoverage`<br>`tests/test_boundary_registry.py::TestRegistryLookup`<br>`tests/test_boundary_registry.py::TestCoverageAlong` | - |
| OBL-S12.1-3 | defineTheRoom | VC-S12.1-3 | Test | ci | - | `tests/test_boundary_registry.py::TestConditionOf`<br>`tests/test_fixed_flow_outlet.py::TestRegistryCondition` | - |
| OBL-S12.1-4 | representTheRoomOnAGrid | VC-S12.1-4 | Test | ci | - | `tests/test_staggered.py::TestEdgeCells`<br>`tests/test_staggered.py::TestObstacleFaceInputs`<br>`tests/test_boundary_staggered.py::TestVents::test_the_box_faces_are_the_faces_between_its_cells_and_the_room` | - |
| OBL-S12.1-5 | defineTheRoom | VC-S12.1-5 | Test | ci | - | `tests/test_boundary_registry.py::TestObstacleFaces`<br>`tests/test_boundary_staggered.py::TestVents::test_the_first_vent_in_configuration_order_takes_a_shared_point`<br>`tests/test_boundary_staggered.py::TestVentOrientations::test_each_vent_writes_its_velocity_with_the_sign_its_face_gives` | - |
| OBL-S12.1-6 | representTheRoomOnAGrid | VC-S12.1-6 | Test | ci | - | `tests/test_mesh.py::TestCellClassification`<br>`tests/test_mesh.py::TestInteriorClustering::test_an_obstacle_on_breakpoints_takes_exactly_its_cells` | - |
| OBL-S12.1-7 | solveTheAirflow | VC-S12.1-7 | Test | ci | - | `tests/test_boundary_staggered.py::TestVents::test_the_box_faces_are_the_faces_between_its_cells_and_the_room`<br>`tests/test_boundary_staggered.py::TestVents::test_the_vent_masks_mark_the_normal_and_tangential_faces`<br>`tests/test_boundary_staggered.py::TestVentOrientations::test_the_vent_masks_mark_every_orientation`<br>`tests/test_boundary_staggered.py::TestVentOrientations::test_two_obstacles_with_vents_on_one_face_name_keep_their_own_faces`<br>`tests/test_wall_functions.py::TestVents` | - |
| OBL-S13-1 | staggered | VC-S13-1 | Test | ci | - | `tests/test_staggered.py::TestFaceVelocities` | - |
| OBL-S13-2 | solver_staggered | VC-S13-2 | Test | ci | - | `tests/test_solver_staggered.py::TestFaceVelocities` | - |
| OBL-S14-1 | momentum | VC-S14-1 | Test | ci | - | `tests/test_momentum.py::TestFieldPathLimits`<br>`tests/test_momentum.py::TestViscosityFaceRule`<br>`tests/test_momentum.py::TestStressSource`<br>`tests/test_momentum.py::TestWallViscosity` | - |
| OBL-S14-2 | turbulence | VC-S14-2 | Test | ci | - | `tests/test_turbulence.py::TestTwoKindsOfStep`<br>`tests/test_turbulence.py::TestBoundaries`<br>`tests/test_turbulence.py::TestStrain`<br>`tests/test_turbulence.py::TestTerms`<br>`tests/test_turbulence.py::TestAdvectionScheme` | - |
| OBL-S14-3 | turbulence | VC-S14-3 | Test | ci | - | `tests/test_turbulence.py::TestConstants` | - |
| OBL-S14-4 | solver_staggered | VC-S14-4 | Test | ci | - | `tests/test_coupled_solve.py::TestTheOuterIteration`<br>`tests/test_coupled_solve.py::TestWhatTheSolverExposes` | - |
| OBL-S15-1 | scalar_scheme | VC-S15-1 | Test | ci | - | `tests/test_scalar_scheme.py::TestHeldCells`<br>`tests/test_scalar_scheme.py::TestConjugateGradient::test_a_held_cell_keeps_its_value_exactly`<br>`tests/test_scalar_scheme.py::TestConjugateGradient::test_the_cap_is_honoured_and_falls_back`<br>`tests/test_scalar_scheme.py::TestConjugateGradient::test_a_negative_converged_cg_value_falls_back_to_jacobi_from_c_star`<br>`tests/test_scalar_scheme.py::TestConjugateGradient::test_a_zero_converged_cg_value_falls_back_too` | - |
| OBL-S15-2 | turbulence | VC-S15-2 | Test | ci | - | `tests/test_turbulence.py::TestPositivity`<br>`tests/test_turbulence.py::TestChecks`<br>`tests/test_coupled_solve.py::TestRefusals::test_a_positivity_error_names_the_outer_iteration` | - |
| OBL-S16-1 | solver_transport | VC-S16-1 | Test | ci | - | `tests/test_solver_transport.py::TestEddyViscosityNoneAndZero` | - |
| OBL-S16-2 | solver_staggered | VC-S16-2 | Test | ci | - | `tests/test_solver_staggered.py::TestEddyViscosity`<br>`tests/test_momentum.py::TestFieldPathLimits` | - |
| OBL-S17-1 | momentum | VC-S17-1 | Test | ci | - | `tests/test_momentum.py::TestObstacleWallStencil`<br>`tests/test_momentum.py::TestObstacleStencilOnEverySide` | - |
| OBL-S17-2 | turbulence | VC-S17-2 | Test | ci | - | `tests/test_wall_functions.py::TestLogLawFloor`<br>`tests/test_wall_functions.py::TestWallViscosity`<br>`tests/test_wall_functions.py::TestWallFaceSelection`<br>`tests/test_wall_functions.py::TestWallCellValues`<br>`tests/test_wall_functions.py::TestTurbulenceBoundaryValues`<br>`tests/test_wall_functions.py::TestInflow` | - |
| OBL-S18-1 | solveTheAirflow | VC-S18-1 | Test | ci | - | `tests/test_fixed_flow_outlet.py::TestResolvedVelocities`<br>`tests/test_fixed_flow_outlet.py::TestStaggeredFaces` | - |
| OBL-T01-1 | carryTheParticles | VC-T01-1 | Test | ci | - | `tests/test_solver_transport.py::TestArgumentChecks::test_the_input_field_is_not_modified_and_the_output_is_fresh`<br>`tests/test_solver_transport.py::TestWithTheRealBoundaryLayer::test_solid_cells_are_zero_after_a_step_and_carry_no_flux` | - |
| OBL-T01-2 | carryTheParticles | VC-T01-2 | Test | ci | - | `tests/test_solver_transport.py::TestAdvection::test_a_domain_face_behind_an_edge_obstacle_carries_no_flux`<br>`tests/test_solver_transport.py::TestWithTheRealBoundaryLayer::test_solid_cells_are_zero_after_a_step_and_carry_no_flux`<br>`tests/test_boundary_concentration.py::TestSolidEdgeCells` | - |
| OBL-T01-3 | carryTheParticles | VC-T01-3 | Test | ci | - | `tests/test_solver_transport.py::TestAdvection::test_an_inlet_carries_its_concentration_and_the_budget_books_it`<br>`tests/test_solver_transport.py::TestAdvection::test_an_outflow_face_carries_the_upwind_cell_and_the_budget_books_it`<br>`tests/test_solver_transport.py::TestAdvection::test_the_inlet_value_is_the_far_node_of_the_first_interior_face`<br>`tests/test_solver_transport.py::TestAdvection::test_a_far_node_inside_an_obstacle_reads_as_the_upstream_value` | - |
| OBL-T01-4 | carryTheParticles | VC-T01-4 | Test | ci | - | `tests/test_diffusion.py`<br>`tests/test_constancy.py` | - |
| OBL-T01-5 | carryTheParticles | VC-T01-5 | Test | ci | - | `tests/test_solver_transport.py::TestConstruction::test_conditions_of_the_wrong_shape_are_refused`<br>`tests/test_solver_transport.py::TestArgumentChecks::test_conditions_of_a_dtype_the_contract_does_not_name_are_refused`<br>`tests/test_solver_transport.py::TestArgumentChecks::test_conditions_with_a_nan_or_a_negative_deposition_are_refused`<br>`tests/test_boundary_concentration.py::TestSynthetic::test_every_array_has_the_documented_shape_dtype_and_is_read_only` | - |
| OBL-T03-1 | carryTheParticles | VC-T03-1 | Test | ci | - | `tests/test_solver_transport.py::TestSettlingAndDeposition` | - |
| OBL-T03-2 | carryTheParticles | VC-T03-2 | Test | ci | - | `tests/test_boundary_concentration.py::TestSynthetic::test_settling_mask_is_the_air_between_and_the_openings_but_not_the_walls`<br>`tests/test_boundary_concentration.py::TestProduct::test_floor_returns_carry_nothing_in_and_settle_out` | - |
| OBL-T05-1 | carryTheParticles | VC-T05-1 | Test | ci | - | `tests/test_conservation_budget.py::TestSolverBudget::test_each_step_books_its_leftover_and_the_budget_closes`<br>`tests/test_conservation_budget.py::TestMassBudgetLeftover`<br>`tests/test_solver_transport.py::TestWithTheRealBoundaryLayer::test_the_budget_closes_with_everything_on_over_an_arbitrary_field` | - |
| OBL-T05-2 | carryTheParticles | VC-T05-2 | Test | ci | - | `tests/test_conservation_budget.py::TestSolverBudget::test_each_step_s_leftover_is_within_its_share`<br>`tests/test_conservation_budget.py::TestSolverBudget::test_the_share_made_the_solve_take_more_sweeps`<br>`tests/test_conservation_budget.py::TestSolverBudget::test_the_first_release_step_gets_a_share_with_its_own_source_in_the_supply`<br>`tests/test_time_integration.py::TestConservationBudget::test_every_steps_leftover_is_within_its_share_and_the_bound_holds` | - |
| OBL-T05-3 | carryTheParticles, runAScenario | VC-T05-3 | Test | ci | - | `tests/test_conservation_budget.py::TestSolverBudget::test_the_refusal_fires_when_the_accumulated_leftover_reaches_the_limit`<br>`tests/test_conservation_budget.py::TestSolverBudget::test_the_refusal_reads_the_supply_not_the_content`<br>`tests/test_time_integration.py::TestConservationBudget::test_a_breach_exits_1_and_leaves_the_checkpoint` | - |
| OBL-T05-4 | carryTheParticles | VC-T05-4 | Test | ci | - | `tests/test_conservation_budget.py::TestLeftover`<br>`tests/test_conservation_budget.py::TestWithoutTheBound` | - |
| OBL-T05-5 | carryTheParticles, runAScenario | VC-T05-5 | Test | ci | - | `tests/test_solver_transport.py::TestRestoreBudgets`<br>`tests/test_conservation_budget.py::TestMassBudgetLeftover::test_a_restore_with_an_unknown_leftover_is_refused`<br>`tests/test_time_integration.py::TestConservationBudget::test_a_restart_carries_the_accumulated_leftover`<br>`tests/test_time_integration.py::TestConservationBudget::test_an_older_run_file_reads_and_its_restart_is_refused` | - |
| OBL-T05-6 | carryTheParticles | VC-T05-6 | Test | ci | - | `tests/test_solver_transport.py::TestArgumentChecks::test_a_nan_face_velocity_is_refused_before_any_arithmetic`<br>`tests/test_solver_transport.py::TestEddyViscosityRefusals::test_a_bad_field_is_refused_and_the_budget_untouched` | - |
| OBL-T05-7 | recordAndPresent | VC-T05-7 | Test | ci | - | `tests/test_io_manager.py::TestFrames::test_what_is_written_is_what_is_read`<br>`tests/test_io_manager.py::TestFrames::test_an_unknown_leftover_is_stored_and_read_back_as_unknown` | - |
| OBL-T09-1 | carryTheParticles | VC-T09-1 | Test | ci | - | `tests/test_boundary_concentration.py::TestSynthetic::test_obstacle_and_edge_faces_take_the_surface_their_normal_gives`<br>`tests/test_boundary_concentration.py::TestSynthetic::test_deposition_surface_override_reaches_exactly_the_overridden_faces`<br>`tests/test_boundary_concentration.py::TestSynthetic::test_classes_differ_only_where_deposition_depends_on_the_class`<br>`tests/test_solver_transport.py::TestWithTheRealBoundaryLayer::test_obstacle_faces_are_booked_as_obstacle_and_domain_faces_by_surface` | - |
| OBL-T09-2 | carryTheParticles | VC-T09-2 | Test | ci | - | `tests/test_particles.py::TestParticlePhysicsUnit::test_all_settling_positive`<br>`tests/test_particles.py::TestParticlePhysicsUnit::test_gravity_orders_the_three_orientations`<br>`tests/test_particles.py::TestParticlePhysicsUnit::test_the_still_air_limits`<br>`tests/test_solver_transport.py::TestSettlingAndDeposition::test_the_floor_removes_once_and_the_floor_row_is_stationary` | - |
| OBL-T10-1 | carryTheParticles | VC-T10-1 | Test | ci | - | `tests/test_boundary_concentration.py::TestProduct::test_a_filtered_supply_carries_the_value_times_one_minus_its_efficiency`<br>`tests/test_boundary_concentration.py::TestProduct::test_clean_supply_carries_nothing_in`<br>`tests/test_boundary_concentration.py::TestSynthetic::test_inflow_is_zero_everywhere_with_no_concentration_key` | - |
| OBL-T12-1 | carryTheParticles | VC-T12-1 | Test | ci | - | `tests/test_solver_transport.py::TestLimiter`<br>`tests/test_scalar_scheme.py::TestUniformField` | - |
| OBL-T12-2 | carryTheParticles | VC-T12-2 | Test | ci | - | `tests/test_scalar_scheme.py::TestPositivity`<br>`tests/test_scalar_scheme.py::TestConjugateGradient::test_the_transport_solver_asks_for_jacobi`<br>`tests/test_solver_transport.py::TestSettlingAndDeposition::test_the_deposition_sink_is_implicit_so_a_thin_cell_cannot_go_negative` | - |
| OBL-T16-1 | runAScenario | VC-T16-1 | Test | ci | - | `tests/test_scenarios.py::TestIntervals` | - |
| OBL-T16-2 | runAScenario | VC-T16-2 | Test | ci | - | `tests/test_scenarios.py::TestFlowStates`<br>`tests/test_scenarios.py::test_the_seal_leaks_slot_and_the_returns_that_take_it`<br>`tests/test_scenarios.py::test_the_joined_supply_is_the_base_velocity_layer_to_rounding` | - |
| OBL-T16-3 | runAScenario | VC-T16-3 | Test | ci | - | `tests/test_scenarios.py::TestFieldsAndConditions` | - |
| OBL-T16-4 | runAScenario | VC-T16-4 | Test | ci | - | `tests/test_scenarios.py::TestIntervals::test_a_configuration_without_a_scenario_is_refused`<br>`tests/test_scenarios.py::TestIntervals::test_a_mesh_of_another_grid_is_refused`<br>`tests/test_scenarios.py::TestVentFailures` | - |
| OBL-T17-1 | runAScenario | VC-T17-1 | Test | ci | - | `tests/test_scenarios.py::TestSources` | - |
| OBL-V01-1 | carryTheParticles, recordAndPresent | VC-V01-1 | Test | ci | - | `tests/test_solver_transport.py::TestFieldHistory`<br>`tests/test_io_manager.py::TestFrames::test_what_is_written_is_what_is_read` | - |
| OBL-V01-2 | recordAndPresent | VC-V01-2 | Test | ci | - | `tests/test_visualize.py::TestClock`<br>`tests/test_visualize.py::TestFlow` | - |
| OBL-V02-1 | recordAndPresent | VC-V02-1 | Test | ci | - | `tests/test_visualize.py::TestTable`<br>`tests/test_visualize.py::TestDeposition` | - |
| OBL-V03-1 | recordAndPresent | VC-V03-1 | Test | ci | - | `tests/test_visualize.py::TestChannel`<br>`tests/test_visualize.py::TestLatency` | - |

## Requirements deferred

An approved requirement that waits for a later phase, with the reason. Every case that verifies it is pending.

| Requirement | Status | Deferred to | Cases |
|---|---|---|---|
| REQ-D08 | deferred | Phase 8: comparing two rooms waits for a second room whose flow settles | VC-D08 |

## Requirements accepted and unverified

An accepted requirement every case of which is pending on later work names no test and no record yet: it is unverified, whatever the checks say of the rest (prompt 120).

None.

## Verification cases

| Case | What it shows | Verifies |
|---|---|---|
| VAL-001 | Poiseuille flow on the staggered solver: the L2 error below 1% on 80x40, uniform and wall-clustered. | REQ-S01, REQ-S02, REQ-S04, REQ-S07, REQ-S08, REQ-S09, REQ-S12, REQ-S16, REQ-S18 |
| VAL-002 | The lid-driven cavity at Re 100 on the staggered solver against marchi_2009_re100: the largest centreline error below 2% of the lid speed; CI runs the case file's 40x40. | REQ-S01, REQ-S03, REQ-S04, REQ-S07, REQ-S08, REQ-S09, REQ-S16, REQ-S18 |
| VAL-003 | Pure diffusion of a Gaussian against the heat kernel: the relative L2 error below 1%. | REQ-T01, REQ-T04, REQ-T07 |
| VAL-004 | A pulse advected in an oblique channel and in a rotating flow: the peak, the shape and the centroid kept, and no cell below zero. | REQ-T01, REQ-T08, REQ-T12 |
| VAL-005 | The Stokes settling velocity of every class within 0.1% of the analytical value. | REQ-T03 |
| VAL-006 | The Brownian diffusion coefficient of every class within 0.1% of the analytical value. | REQ-T04 |
| VAL-007 | The solver's own budget closes on an arbitrary face field and on the VAL-001 faces, with and without an eddy viscosity field. | REQ-S04, REQ-T05, REQ-T13 |
| VAL-008 | The observed order of the limited transport scheme on a smooth monotone front, the Courant number halved per refinement, within 0.2 of 2 between the grid pairs whose coarser grid holds at least ten cells across the front; the upwind control, the instrument's own tests and the plants that must fail the criterion. | REQ-N02 |
| VAL-009 | The alert's step is the crossing step, and the fields the monitor reads are not writeable and are unchanged across every update of a run. | REQ-A01, REQ-A06 |
| VAL-010 | The deposition velocity by surface within 0.1% of the analytical values: Lai and Nazaroff's Table 2 forms, at three friction velocities and the three orientations (amended 2026-12-19, prompt 121; until then the film's D / delta and v_s + D / delta). | REQ-T09 |
| VAL-011 | The HEPA efficiency's interpolation within 0.1% of the algebraic reference. | REQ-T10 |
| VAL-012 | A uniform field stays uniform to the bound the stopping rule's imbalance sets, with and without an eddy viscosity field. | REQ-S13, REQ-T11, REQ-T13 |
| VAL-013 | The Smith and Hutton case stays within its inlet's bounds at every step, with and without an eddy viscosity field; the unlimited face value breaks them. | REQ-T12, REQ-T13 |
| VAL-014 | A sealed box loses mass at the settling velocity over its height; the increment on the floor face breaks the line. | REQ-T03, REQ-T12 |
| VAL-023 | The cavity at Re 100 spun up from rest on a fixed 20x20 grid at four steps: the observed order in time of BDF2 and of its implicit Euler control. | REQ-N04 |
| VAL-024 | A line source in decaying grid turbulence: the plume's width within 20% of the measured one at 20 and 50 mesh lengths on 280x50, with the readers, the allowances, the digitised data and the planted defects. | REQ-S14, REQ-T14 |
| VAL-024-R | The same comparison on the harness rows of 280x50 and 560x100, run on the machine of record and stored with the benchmarks. | REQ-T14 |
| VAL-025 | Deposition against Lai and Nazaroff's model. Inside the paper's range, friction velocities of 0.3 to 3 cm/s at a particle density of 1.0 g/cm^3: the computed deposition velocity for upward, downward and vertical surfaces within 10% of the curves of the paper's figure 4. Above it, to the product's largest friction velocity of 0.28 m/s: the closed forms within 10% of a numerical integration of the paper's equation 11 only, which is beyond the range the paper checks (amended 2026-12-20, prompt 122). This checks the implementation of the model, not deposition in a room; it is a verification case. | REQ-T09 |
| VC-A01-1 | The tests that pin OBL-A01-1. | OBL-A01-1 |
| VC-A01-2 | The tests that pin OBL-A01-2. | OBL-A01-2 |
| VC-A02 | The register's Verified By says Unit test: the loader's tests of the sensors section (read from the YAML, refused outside the domain or named twice) and the monitor's reading of each sensor at the cell of its position. | REQ-A02 |
| VC-A02-1 | The tests that pin OBL-A02-1. | OBL-A02-1 |
| VC-A03 | The two forms of the thresholds and their cumulative comparison: the size mapping and the ISO class number read by the loader, the channels formed, an alert, a map, the recovery and the frames' readers opening on the sum exactly at the limit, a run's maps the channels of its own fields, each record's counting read back, and no ranking or role search over two countings. | REQ-A03 |
| VC-A03-1 | The tests that pin OBL-A03-1. | OBL-A03-1 |
| VC-A03-2 | The tests that pin OBL-A03-2. | OBL-A03-2 |
| VC-A03-3 | The tests that pin OBL-A03-3. | OBL-A03-3 |
| VC-A04 | On an 80x30 door opened twice, the run record's latencies from the monitor and from the arrival maps at the sensors' cells agree bitwise and equal the stored sensor series' rule; the rule on planted series. | REQ-A04 |
| VC-A04-1 | The tests that pin OBL-A04-1. | OBL-A04-1 |
| VC-A04-2 | The tests that pin OBL-A04-2. | OBL-A04-2 |
| VC-A04-3 | The tests that pin OBL-A04-3. | OBL-A04-3 |
| VC-A05 | The door, the breach and the dust release on 80x30, the units from the run files alone, the file's four sensors and the searched four scored over the same units and ranked, the searched no worse under each rule, the free optimum bounding the mountable; the rules, the search against brute force and the candidates on planted maps and a small mesh. | REQ-A05 |
| VC-A05-1 | The tests that pin OBL-A05-1. | OBL-A05-1 |
| VC-A05-2 | The tests that pin OBL-A05-2. | OBL-A05-2 |
| VC-A05-3 | The tests that pin OBL-A05-3. | OBL-A05-3 |
| VC-A05-4 | The tests that pin OBL-A05-4. | OBL-A05-4 |
| VC-A05-5 | The tests that pin OBL-A05-5. | OBL-A05-5 |
| VC-A05-6 | The tests that pin OBL-A05-6. | OBL-A05-6 |
| VC-A06-1 | The tests that pin OBL-A06-1. | OBL-A06-1 |
| VC-A06-I | Architecture review: the monitor reads concentration fields and holds no reference it writes through. | REQ-A06 |
| VC-A07 | The per-cell clear times, the layout's and the room's clear times, the premature interval and the area fraction, read from run files, among them one whose frames put a channel at its limit by the sum alone. | REQ-A07 |
| VC-A07-1 | The tests that pin OBL-A07-1. | OBL-A07-1 |
| VC-A07-2 | The tests that pin OBL-A07-2. | OBL-A07-2 |
| VC-A07-3 | The tests that pin OBL-A07-3. | OBL-A07-3 |
| VC-C01-1 | The tests that pin OBL-C01-1. | OBL-C01-1 |
| VC-C01-2 | Architecture review: a change of a configuration field reaches every part that reads it. | OBL-C01-2 |
| VC-C01-3 | Architecture review: a key's choices and bounds are the configuration module's constants, imported where they are read. | OBL-C01-3 |
| VC-C01-4 | The tests that pin OBL-C01-4. | OBL-C01-4 |
| VC-C01-I | Architecture review: no simulation parameter is defined outside the configuration, and the parts read each from it. | REQ-C01 |
| VC-C02 | The loader's refusals at load: a missing section or key, a value of the wrong type, not finite or out of range, each naming the key. | REQ-C02 |
| VC-C02-1 | The tests that pin OBL-C02-1. | OBL-C02-1 |
| VC-C02-10 | The tests that pin OBL-C02-10. | OBL-C02-10 |
| VC-C02-11 | The tests that pin OBL-C02-11. | OBL-C02-11 |
| VC-C02-12 | The tests that pin OBL-C02-12. | OBL-C02-12 |
| VC-C02-13 | The tests that pin OBL-C02-13. | OBL-C02-13 |
| VC-C02-14 | The tests that pin OBL-C02-14. The class TestBackendKey is named test by test: its test_core_is_read_where_its_module_imports needs the compiled module and skips in CI, and the rule is pinned without it by test_core_loads_where_its_module_does_not_import (the module hidden, so it runs where the core is built as well). | OBL-C02-14 |
| VC-C02-2 | The tests that pin OBL-C02-2. | OBL-C02-2 |
| VC-C02-3 | The tests that pin OBL-C02-3. | OBL-C02-3 |
| VC-C02-4 | The tests that pin OBL-C02-4. | OBL-C02-4 |
| VC-C02-5 | The tests that pin OBL-C02-5. | OBL-C02-5 |
| VC-C02-6 | The tests that pin OBL-C02-6. | OBL-C02-6 |
| VC-C02-7 | The tests that pin OBL-C02-7. | OBL-C02-7 |
| VC-C02-8 | The tests that pin OBL-C02-8. | OBL-C02-8 |
| VC-C02-9 | The tests that pin OBL-C02-9. | OBL-C02-9 |
| VC-C03 | A scenario file over its base: its own sections merged over the base's, and the reference scenarios extending the default room. | REQ-C03 |
| VC-C03-1 | The tests that pin OBL-C03-1. | OBL-C03-1 |
| VC-C03-2 | The tests that pin OBL-C03-2. | OBL-C03-2 |
| VC-C04-1 | Architecture review: each physical constant is defined in src/constants.py alone. | OBL-C04-1 |
| VC-C04-I | Architecture review: each physical constant is defined in src/constants.py alone. | REQ-C04 |
| VC-D01 | The batch on 80x30: the zero background and its refusal, the lattice's exclusions, linearity at two release sizes, a spot equal to a direct run of the same release, the resume after a kill between and during spots, and the batch file against the release record's contract. | REQ-D01 |
| VC-D01-I | The release record's contract in the model (CFD_Interfaces::ReleaseRecord), read by the reviewer in its generated form; prompt 113's page reads it. | REQ-D01 |
| VC-D02 | Detection at, just below and just above the floor; the default floor's arithmetic; the first time a level is reached against the frames scanned, and between levels against the stated interpolation. | REQ-D02 |
| VC-D03 | Coverage with weights and a budget against an independent count on synthetic records and on the 80x30 batch. | REQ-D03 |
| VC-D04 | The greedy against every addition scored by brute force, and its tie to the lowest index; the candidate rules of configs/decision/page.yaml (prompt 120, AUD-09: below a height on any surface, stands over a floor return, a door's leaf, a gap too narrow to reach; prompt 121: stands near a door; prompt 124: a machine's vent), each read from the one configuration, each geometric rule against a computation of its own on the product room with its plant, and the page and the reference leaving out the same points. | REQ-D04 |
| VC-D04-F | A layout reported beside others in a room after two failures (prompt 124): the failed room's configuration is the designed one after those failures alone, its batch the default's in its own room, its records judged with the designed room's places, a layout carried from one room to the other by position, and the report's tables and scored predictions the committed numbers. | REQ-D04 |
| VC-D04-P | The failed room's committed numbers regenerated from the batch files, on the machine of record, which holds them. | REQ-D04 |
| VC-D05 | A known release recovered in the consistent set, the set against a search over release times, and the plant that ignores the silent sensors; no release time after the first detection, the silent sensors judged over the window watched, the best time clamped into the interval reported with it, and releases of sizes off the ladder against the same search (prompt 120, AUD-01), each with its plant. | REQ-D05 |
| VC-D06 | The clean time against an independent scan of a stored room maximum series, with the hold: clean from the first frame after the last one dirty, the batch's stop and the reference agreeing on it on the 80x30 batch; and the median the page states, the two middle values meaned on an even count (prompt 120, AUD-02). | REQ-D06 |
| VC-D07 | The page's parity with the reference in Node: every answer of a fixed set of states equal within 1e-9 absolute and 1e-12 relative on the 80x30 trial's data, time budgets taken from the records among them, each of the plants in the page (a weight dropped, the silent sensors ignored, the hold ignored, a level one rung off, the budget ignored in coverage and in greedy; prompt 120: causality dropped, the window ignored, the release time not clamped, the clean time from the last frame dirty, the lower middle value as the median) and one in the converter failing; and no network address in the page's files. The product's data, the same states, is recorded in docs/reports/probe113. | REQ-D07 |
| VC-D08 | Waiting on a second room (Alex, 2026-12-16): the adapted room is parked until 3D (docs/reports/phase7_adapted_room.md), and the page's switcher and comparison return with a second room. When they do: two rooms' records read by the reference and the page, each room's comparison measures equal to the reference's within VC-D07's tolerance with a plant in the comparison failing, and the page naming each room's class beside its answers. | REQ-D08 |
| VC-D09 | One layout over many room states (prompt 126): on small rooms, the dust released in the air or gone by an outlet or a surface, a fan returning what it draws, the march's readings those of its equations solved directly, a flow its rule did not stop refused, a state without one named and given no share, and the choice of two places the best of every pair; and the committed report, its tables the numbers, the gate held in the three rooms and failed by the coarse grid, every estimate labelled one, and the held-back predictions as committed. | REQ-D09 |
| VC-D09-P | The report's numbers regenerated from the states' estimates and the three full batches, on the machine of record, which holds them. | REQ-D09 |
| VC-D14-1 | The tests that pin REQ-T15. | REQ-T15 |
| VC-D14-2 | The tests that pin REQ-T16. | REQ-T16 |
| VC-D14-3 | The tests that pin REQ-T17. | REQ-T17 |
| VC-D14-4 | The tests that pin REQ-T18. | REQ-T18 |
| VC-D14-5 | The tests that pin REQ-T19. | REQ-T19 |
| VC-D14-6 | The tests that pin REQ-T20. | REQ-T20 |
| VC-D14-7 | The tests that pin REQ-T21. | REQ-T21 |
| VC-D14-8 | The tests that pin REQ-T22. | REQ-T22 |
| VC-D14-9 | The tests that pin REQ-T23. | REQ-T23 |
| VC-D15-1 | The tests that pin REQ-A08. | REQ-A08 |
| VC-D18-1 | The tests that pin REQ-T24. | REQ-T24 |
| VC-N01 | The stable step is cfl_number over the sum of the directional rates in the worst cell, and a step above it is refused. | REQ-N01 |
| VC-N01-1 | The tests that pin OBL-N01-1. | OBL-N01-1 |
| VC-N03 | Level 1: the parity modules of the CPU core and the device, each block against the reference given the same inputs; level 2: the run comparison of the five product scenarios on 80x30 and of the probe's runs on 320x120 within ADR-017 H's band (docs/reports/phase6_end_to_end.md). Run on the machine of record and, for the CPU core, in CI's core job. | REQ-N03 |
| VC-N03-1 | The tests that pin OBL-N03-1. | OBL-N03-1 |
| VC-N03-2 | The tests that pin OBL-N03-2. | OBL-N03-2 |
| VC-N03-3 | The tests that pin OBL-N03-3. | OBL-N03-3 |
| VC-N03-4 | The tests that pin OBL-N03-4. | OBL-N03-4 |
| VC-N03-5 | The tests that pin OBL-N03-5. | OBL-N03-5 |
| VC-N03-6 | The tests that pin OBL-N03-6. | OBL-N03-6 |
| VC-N03-7 | The tests that pin OBL-N03-7. | OBL-N03-7 |
| VC-N04-1 | The tests that pin OBL-N04-1. | OBL-N04-1 |
| VC-N04-2 | The tests that pin OBL-N04-2. | OBL-N04-2 |
| VC-N04-3 | The tests that pin OBL-N04-3. | OBL-N04-3 |
| VC-S01 | The stopping rule's conditions on synthetic histories, what the solver hands condition (e) each outer iteration, and the developed Couette flow stopped by the rule. | REQ-S01 |
| VC-S01-1 | The tests that pin OBL-S01-1. | OBL-S01-1 |
| VC-S01-2 | The tests that pin OBL-S01-2. | OBL-S01-2 |
| VC-S01-3 | The tests that pin OBL-S01-3. | OBL-S01-3 |
| VC-S01-R | The Annex 20 room and the product room stopped by the rule on the machine of record (VAL-017 and VAL-018), their rows stored with the benchmarks. | REQ-S01 |
| VC-S04 | The corrector's residual is the corrected faces' mass imbalance cell by cell. | REQ-S04 |
| VC-S04-1 | The tests that pin OBL-S04-1. | OBL-S04-1 |
| VC-S05-1 | The tests that pin OBL-S05-1. | OBL-S05-1 |
| VC-S05-2 | The tests that pin OBL-S05-2. | OBL-S05-2 |
| VC-S05-I | Architecture review: the outer loop is SIMPLE, a momentum prediction then a pressure correction keeping the corrected fields. | REQ-S05 |
| VC-S06 | The register's Verified By: tests/test_core_parity.py, the building blocks against the reference, and the Phase 6 end-to-end benchmark, whole runs of the five product scenarios on the core against the reference's; with the backend's run of a scenario on both backends. The core is not built in CI's test job, so its tests are collected there and run in the core job and on the machine of record. | REQ-S06 |
| VC-S06-1 | The tests that pin OBL-S06-1. Two of them run on Linux alone (the child's inherited file, the file held by another process), as CI's test job does; elsewhere they skip with a reason that names the platform, which the tool reads as not run here, neither a pass nor a failure (prompt 119). | OBL-S06-1 |
| VC-S06-2 | The tests that pin OBL-S06-2. | OBL-S06-2 |
| VC-S06-3 | The tests that pin OBL-S06-3. | OBL-S06-3 |
| VC-S06-4 | The tests that pin OBL-S06-4. | OBL-S06-4 |
| VC-S06-5 | The tests that pin OBL-S06-5. | OBL-S06-5 |
| VC-S06-6 | The tests that pin OBL-S06-6. | OBL-S06-6 |
| VC-S06-7 | The tests that pin OBL-S06-7. | OBL-S06-7 |
| VC-S07-1 | The tests that pin OBL-S07-1. | OBL-S07-1 |
| VC-S07-2 | The tests that pin OBL-S07-2. | OBL-S07-2 |
| VC-S07-I | Architecture review: pressure at the cell centres, u on the east-west faces and v on the north-south faces. | REQ-S07 |
| VC-S08 | Conjugate gradients against a dense solve, the stop, the floor, the true-residual check and the cap; the multigrid preconditioner's operators, symmetry and positivity, and the two keys' paths bitwise. | REQ-S08 |
| VC-S08-1 | The tests that pin OBL-S08-1. | OBL-S08-1 |
| VC-S08-2 | The tests that pin OBL-S08-2. | OBL-S08-2 |
| VC-S08-3 | The tests that pin OBL-S08-3. | OBL-S08-3 |
| VC-S08-4 | The tests that pin OBL-S08-4. | OBL-S08-4 |
| VC-S08-5 | The tests that pin OBL-S08-5. | OBL-S08-5 |
| VC-S09-1 | The tests that pin OBL-S09-1. | OBL-S09-1 |
| VC-S09-2 | The tests that pin OBL-S09-2. | OBL-S09-2 |
| VC-S09-3 | The tests that pin OBL-S09-3. | OBL-S09-3 |
| VC-S10 | The velocity and pressure under-relaxation factors are read from the configuration and refused out of range, and alpha_turbulence with the turbulence section. | REQ-S10 |
| VC-S11 | Each axis stretched by its ratio or its wall spacing, the other derived, symmetric and closing on its length exactly, or clustered between breakpoints, and the loader reading the mesh section. | REQ-S11 |
| VC-S11-1 | The tests that pin OBL-S11-1. | OBL-S11-1 |
| VC-S11-2 | The tests that pin OBL-S11-2. | OBL-S11-2 |
| VC-S12 | The normal components written on the domain faces exactly, the tangential and outlet data the predictor and the corrector read. | REQ-S12 |
| VC-S12-1 | The tests that pin OBL-S12-1. | OBL-S12-1 |
| VC-S12-2 | The tests that pin OBL-S12-2. | OBL-S12-2 |
| VC-S12-3 | The tests that pin OBL-S12-3. | OBL-S12-3 |
| VC-S12-4 | The tests that pin OBL-S12-4. | OBL-S12-4 |
| VC-S12-5 | The tests that pin OBL-S12-5. | OBL-S12-5 |
| VC-S12.1 | The registry's coverage, conditions and lookup, and the velocity and concentration layers agreeing on which faces are inlets. | REQ-S12.1 |
| VC-S12.1-1 | The tests that pin OBL-S12.1-1. | OBL-S12.1-1 |
| VC-S12.1-2 | The tests that pin OBL-S12.1-2. | OBL-S12.1-2 |
| VC-S12.1-3 | The tests that pin OBL-S12.1-3. | OBL-S12.1-3 |
| VC-S12.1-4 | The tests that pin OBL-S12.1-4. | OBL-S12.1-4 |
| VC-S12.1-5 | The tests that pin OBL-S12.1-5. | OBL-S12.1-5 |
| VC-S12.1-6 | The tests that pin OBL-S12.1-6. | OBL-S12.1-6 |
| VC-S12.1-7 | The tests that pin OBL-S12.1-7. | OBL-S12.1-7 |
| VC-S13 | The face velocities' first two promises bitwise, and the continuity clause remeasured from the exposed faces on VAL-001 at 40x20. | REQ-S13 |
| VC-S13-1 | The tests that pin OBL-S13-1. | OBL-S13-1 |
| VC-S13-2 | The tests that pin OBL-S13-2. | OBL-S13-2 |
| VC-S14 | Decaying turbulence in both variants (VAL-015), the developed Couette flow (VAL-016), the coupled solve's first outer iteration by hand, the momentum coupling under a varying viscosity, and VAL-024's decay clause. | REQ-S14 |
| VC-S14-1 | The tests that pin OBL-S14-1. | OBL-S14-1 |
| VC-S14-2 | The tests that pin OBL-S14-2. | OBL-S14-2 |
| VC-S14-3 | The tests that pin OBL-S14-3. | OBL-S14-3 |
| VC-S14-4 | The tests that pin OBL-S14-4. | OBL-S14-4 |
| VC-S14-R | The Annex 20 room, the backward-facing step and the impinging jet: their loaders, data and readers, and their harness rows reported on the machine of record (VAL-017, VAL-019, VAL-020). | REQ-S14 |
| VC-S15 | k and eps positive at every non-SOLID cell: the coupled solve's positivity error, the fields with production on in both variants and schemes against the planted explicit decay, and decaying turbulence. | REQ-S15 |
| VC-S15-1 | The tests that pin OBL-S15-1. | OBL-S15-1 |
| VC-S15-2 | The tests that pin OBL-S15-2. | OBL-S15-2 |
| VC-S16 | The None and zero eddy viscosity paths bitwise the laminar solve and prediction. | REQ-S16 |
| VC-S16-1 | The tests that pin OBL-S16-1. | OBL-S16-1 |
| VC-S16-2 | The tests that pin OBL-S16-2. | OBL-S16-2 |
| VC-S17 | The wall functions against their formulas and the floor, the faces and cells that take one, the developed Couette flow, and the obstacle wall stencil and its hook. | REQ-S17 |
| VC-S17-1 | The tests that pin OBL-S17-1. | OBL-S17-1 |
| VC-S17-2 | The tests that pin OBL-S17-2. | OBL-S17-2 |
| VC-S18 | The configuration rules, the resolved velocities, the staggered and concentration faces on a channel, and the product room's balance on four meshes. | REQ-S18 |
| VC-S18-1 | The tests that pin OBL-S18-1. | OBL-S18-1 |
| VC-T01-1 | The tests that pin OBL-T01-1. | OBL-T01-1 |
| VC-T01-2 | The tests that pin OBL-T01-2. | OBL-T01-2 |
| VC-T01-3 | The tests that pin OBL-T01-3. | OBL-T01-3 |
| VC-T01-4 | The tests that pin OBL-T01-4. | OBL-T01-4 |
| VC-T01-5 | The tests that pin OBL-T01-5. | OBL-T01-5 |
| VC-T02 | The configuration and the particle physics carry the five sizes 0.1, 0.3, 0.5, 1.0 and 5.0 um. | REQ-T02 |
| VC-T03-1 | The tests that pin OBL-T03-1. | OBL-T03-1, REQ-T03 |
| VC-T03-2 | The tests that pin OBL-T03-2. | OBL-T03-2 |
| VC-T05 | The leftover's booking, each step's share and the refusal, on the scheme, the solver and a run's window spanning a release; and (prompt 120, AUD-06) the leftover's account, signed and as the running sum of its absolute value, stated apart from the booking's closure. | REQ-T05 |
| VC-T05-1 | The tests that pin OBL-T05-1. | OBL-T05-1 |
| VC-T05-2 | The tests that pin OBL-T05-2. | OBL-T05-2 |
| VC-T05-3 | The tests that pin OBL-T05-3. | OBL-T05-3 |
| VC-T05-4 | The tests that pin OBL-T05-4. | OBL-T05-4 |
| VC-T05-5 | The tests that pin OBL-T05-5. | OBL-T05-5 |
| VC-T05-6 | The tests that pin OBL-T05-6. | OBL-T05-6 |
| VC-T05-7 | The tests that pin OBL-T05-7. | OBL-T05-7 |
| VC-T06 | A drift field is accepted, applied on the interior faces and bounded in the stable step. | REQ-T06 |
| VC-T06-I | Architecture review: the drift parameter stays in the solver's interface though v1 passes none. | REQ-T06 |
| VC-T09-1 | The tests that pin OBL-T09-1. | OBL-T09-1 |
| VC-T09-2 | The tests that pin OBL-T09-2. | OBL-T09-2 |
| VC-T10-1 | The tests that pin OBL-T10-1. | OBL-T10-1 |
| VC-T12-1 | The tests that pin OBL-T12-1. | OBL-T12-1 |
| VC-T12-2 | The tests that pin OBL-T12-2. | OBL-T12-2, REQ-T12 |
| VC-T13 | The face diffusivity with an eddy viscosity field: a dense solve with a piecewise diffusivity, the face rule by hand, the refusals, positivity, and the path without a field. | REQ-T01, REQ-T13 |
| VC-T16-1 | The tests that pin OBL-T16-1. | OBL-T16-1 |
| VC-T16-2 | The tests that pin OBL-T16-2. | OBL-T16-2 |
| VC-T16-3 | The tests that pin OBL-T16-3. | OBL-T16-3 |
| VC-T16-4 | The tests that pin OBL-T16-4. | OBL-T16-4 |
| VC-T17-1 | The tests that pin OBL-T17-1. | OBL-T17-1 |
| VC-U01 | Each answer's sentence read against the reference's value for the page's default state, by a reader who did not build the page: the sentences as a browser showed them, and the screenshot of the default state. | REQ-U01 |
| VC-U01-P | The same page on the product's records, and the committed figures of the website against the round's tables and their own regeneration, and each room's data file unpacked to its records and run, on the machine of record, which holds the records and the run files. | REQ-U01 |
| VC-U01-T | What someone who has never seen the project finds on the page (prompt 123): the answers before the map that supports them, the equipment named as in the videos, the identifiers kept to the technical details; a share said to be of simulated releases in every current text; the counts and shares of the website's figures on small records by hand; and a room's data file unpacking to the records, the velocities and the plume it was packed from (prompt 126). The 80x30 trial's runs ([trial]), in CI. | REQ-U01 |
| VC-U02 | Every input that sets an answer shown beside the answers with its value, its default and the default's source, in the screenshot of the default state. | REQ-U02 |
| VC-U02-T | The strip of assumptions and the three short limits shown when the page loads, with nothing opened, and every setting moved off its default shown beside that default (prompt 123). The 80x30 trial's runs, in CI. | REQ-U02 |
| VC-U03-P | The same classes on the product's records ([product]), which are local: they skip in CI and run on the machine of record, where the reconciliation reads a failure of any run and the report holds the product's results. | REQ-U03 |
| VC-U03-T | The words the page shows, read from the page running in a stand-in for the browser's document (tests/js/page.mjs) and compared with text made from the batch file and the configuration files: a capped spot not shown clean within the run and only the bound its run confirms, its end less the hold (prompt 114, "longer than" before it); a release size outside the records' range, a traced range reaching outside it, a level below the ladder, and (prompt 120) a time watched shorter than the detections' span each refused in words with no number from the records; and an input no answer can use shown as no answer, with a visible message naming it. The 80x30 trial's runs of these classes ([trial]), run in CI; the product's are VC-U03-P (prompt 120, AUD-22: the case was one, on the machine of record, which read no pass of the trial's runs in CI). Prompt 124: the website's figures hold no number for a spot not shown clean. | REQ-U03 |
| VC-U04 | The page opened in Chrome with its networking refused, double-clicked from its folder and served from a local static server, and every control timed from its change to the next frame painted, on Alex's machine. | REQ-U04 |
| VC-U05-P | The same page on the product's records with the shares measured on them, on the machine of record, which holds the records. | REQ-U05 |
| VC-U05-R | Each coverage of a chosen layout the README and a report written since REQ-U05 quote: the share on releases kept out of the choice first, and any share on the releases the layout was chosen on named as that. | REQ-U05 |
| VC-U05-T | The share of a layout the tool chose (prompt 128): at the settings the page's data hold a share on releases kept out of the choice for, that share before the best layout's own; at any other setting, and where the reader takes the best layout as their own, the share labelled as scored on the releases the layout was chosen on; and the unseen share read for its own records file alone. The 80x30 trial's runs, with made-up unseen shares, in CI. | REQ-U05 |
| VC-V01 | Manual review: the reviewer watches each scenario's video and checks that it shows the contamination's evolution over the run (docs/reports/phase7_visualize.md, prompt 109). | REQ-V01 |
| VC-V01-1 | The tests that pin OBL-V01-1. | OBL-V01-1 |
| VC-V01-2 | The tests that pin OBL-V01-2. | OBL-V01-2 |
| VC-V02 | Manual review: the videos show the 0.5 um channel in the air, and the deposition figure compares the smallest and largest classes by the share each deposits, from the run files' last budgets. | REQ-V02 |
| VC-V02-1 | The tests that pin OBL-V02-1. | OBL-V02-1 |
| VC-V03 | Manual review: the configured and the searched layouts are drawn over the room, each sensor's state changing when the channel shown reaches its threshold. | REQ-V03 |
| VC-V03-1 | The tests that pin OBL-V03-1. | OBL-V03-1 |
| VC-V03-T | The register's test: a sensor on at or above the channel's limit, read as the channel's sum, each layout reading its own cells. | REQ-V03 |
| VC-V04 | Built by the flow slice (prompt 117): the convergence record written with a flow state and read back bitwise, an older file read as convergence not recorded, a record one iteration short refused writing and reading; on 80x30 the reference's record read back equal to the solver's own series, its stopping rule's readings the values the rule stopped on; and (prompt 118) the cavity's laminar solve under velocity_step, its residual series and the residual it stopped on read back. Prompt 120 (AUD-14): a state read for a march, from a kept file or the run file a restart continues, refused unless its rule stopped it at the rule's current version, an explicit flag the only way past, recorded in the run file; the batch file naming its flow's stop, count, version and hash and the page's data refused without them; the plots of a field its rule did not stop labelled so. The reference backend's test evidence, run in CI's test job. | REQ-V04 |
| VC-V04-D | The demonstration on the device (prompt 117): the dust scenario's flow state on 80x30 solved on the device, alone and under the device's lock, on the machine of record, its record read back from the run file and compared with the solve's own, the three series bitwise. Its report is docs/reports/model_slice_flow.md. The run file records the commit as unknown: the run started at 10:07:56 local time on 2026-12-17, from a scratch tree outside git, and commit 11685aa is dated 10:16:38; compared afterwards (prompt 118), the tree's sources equal that commit's. A demonstration is settled at review: the reviewer reads the run's record against its report. | REQ-V04 |
| VC-V04-M | The same on the CPU core, the second CPU backend's test evidence: the core's record against its solve under error_estimate (the dust scenario on 80x30) and under velocity_step (the cavity on 16x16). The tests skip without the compiled core, as in CI's test job, whose results the reconciliation reads; CI's core job runs them as parity tests (prompt 118), and the machine of record's run of them is in the records: slice 2's report for the dust scenario's, and the clean run of prompt 118's plants for both. | REQ-V04 |
