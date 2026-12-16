<!-- GENERATED from System-model/*.sysml (model hash 954640c8cbda0edc). Do not edit by hand. -->
# Traceability matrix

- Model: `System-model/` (00_types.sysml, 01_context.sysml, 02_interfaces.sysml, 03_architecture.sysml, 04_behavior.sysml, 05_requirements.sysml, 06_verification.sysml, 07_views.sysml)
- Model hash: `954640c8cbda0edc`
- Regenerate: `scripts/sysml.ps1 all` (Windows) or `bash scripts/sysml_wsl.sh all` (WSL2)

A result is never written here or in the model (ADR-019 D.3). A case that runs in CI is settled by the test run's own JUnit XML, which `sysml_tool.py reconcile --junit FILE` reads; a case run on the machine of record names the report that holds its result.

| Requirement | Satisfied by | Case | Method | Runs on | Tests | Records |
|---|---|---|---|---|---|---|
| REQ-A06 | monitor | VAL-009 | Test | ci | `tests/test_alert_latency.py` | - |
| REQ-A06 | monitor | VC-A06-I | Inspection | review | - | `docs/REVIEW_POLICY.md`<br>`CLAUDE.md` |
| REQ-A08 | io_manager, monitor, time_integration | VC-D15-1 | Test | ci | `tests/test_alert_latency.py::TestScenarioRun::test_the_stored_readings_are_the_frames_cell_values`<br>`tests/test_alert_latency.py::TestScenarioRun::test_the_alert_table_is_the_one_the_sensor_series_implies`<br>`tests/test_alert_latency.py::TestRestart`<br>`tests/test_monitor.py::TestState`<br>`tests/test_io_manager.py::TestAlerts` | - |
| REQ-D01 | release_batch | VC-D01 | Test | ci | `tests/test_release_batch.py::TestTheRoom`<br>`tests/test_release_batch.py::TestTheStop`<br>`tests/test_release_batch.py::TestTheRuns`<br>`tests/test_release_batch.py::TestTheRecordContract` | - |
| REQ-D01 | release_batch | VC-D01-I | Inspection | review | - | `System-model/generated/RECORDS.json` |
| REQ-D02 | decision_reference | VC-D02 | Test | ci | `tests/test_decision_reference.py::TestDetection` | - |
| REQ-D03 | decision_reference | VC-D03 | Test | ci | `tests/test_decision_reference.py::TestCoverage`<br>`tests/test_release_batch.py::TestTheReferenceOnTheBatch` | - |
| REQ-D04 | decision_reference | VC-D04 | Test | ci | `tests/test_decision_reference.py::TestPlacement` | - |
| REQ-D05 | decision_reference | VC-D05 | Test | ci | `tests/test_decision_reference.py::TestBacktracking` | - |
| REQ-D06 | decision_reference | VC-D06 | Test | ci | `tests/test_decision_reference.py::TestCleanTime` | - |
| REQ-D07 | decision_page | VC-D07 | Test | ci | `tests/test_decision_page.py::TestParity`<br>`tests/test_decision_page.py::TestNoNetwork` | - |
| REQ-D08 | decision_page, decision_reference | VC-D08 | Test | machineOfRecord | `tests/test_decision_page.py::TestTheRooms`<br>`tests/test_decision_page.py::TestParity`<br>`tests/test_adapted_room.py` | `docs/reports/phase7_adapted_room.md` |
| REQ-D08 | decision_page, decision_reference | VC-D08-I | Inspection | review | - | `docs/reports/probe114/rooms_purpose_built.png`<br>`docs/reports/probe114/rooms_adapted.png`<br>`docs/reports/probe114/rooms_comparison.png` |
| REQ-N01 | solver_transport, time_integration | VC-N01 | Test | ci | `tests/test_solver_transport.py::TestStableDt`<br>`tests/test_solver_transport.py::TestArgumentChecks::test_a_step_above_stable_dt_raises` | - |
| REQ-T01 | scalar_scheme, solver_transport | VAL-003 | Test | ci | `tests/test_diffusion.py` | - |
| REQ-T01 | scalar_scheme, solver_transport | VAL-004 | Test | ci | `tests/test_advection.py` | - |
| REQ-T01 | scalar_scheme, solver_transport | VC-T13 | Test | ci | `tests/test_scalar_scheme.py::TestPiecewiseDiffusivity`<br>`tests/test_solver_transport.py::TestEddyViscosityFaceRule`<br>`tests/test_solver_transport.py::TestEddyViscosityRefusals`<br>`tests/test_solver_transport.py::TestEddyViscosityPositivity`<br>`tests/test_solver_transport.py::TestEddyViscosityNoneAndZero`<br>`tests/test_solver_transport.py::TestEddyViscosityIsADiffusivity` | - |
| REQ-T02 | particles, solver_transport | VC-T02 | Test | ci | `tests/test_particles.py::TestParticlePhysicsUnit::test_n_classes`<br>`tests/test_config.py::TestSimConfigValid::test_particle_attributes` | - |
| REQ-T03 | particles, solver_transport | VAL-005 | Test | ci | `tests/test_particles.py::TestSettlingVelocityValidation` | - |
| REQ-T03 | particles, solver_transport | VAL-014 | Test | ci | `tests/test_sealed_box.py` | - |
| REQ-T03 | particles, solver_transport | VC-T03-1 | Test | ci | `tests/test_solver_transport.py::TestSettlingAndDeposition` | - |
| REQ-T04 | particles, solver_transport | VAL-003 | Test | ci | `tests/test_diffusion.py` | - |
| REQ-T04 | particles, solver_transport | VAL-006 | Test | ci | `tests/test_particles.py::TestDiffusionCoefficientValidation` | - |
| REQ-T05 | scalar_scheme, solver_transport, time_integration | VAL-007 | Test | ci | `tests/test_conservation.py` | - |
| REQ-T05 | scalar_scheme, solver_transport, time_integration | VC-T05 | Test | ci | `tests/test_conservation_budget.py`<br>`tests/test_time_integration.py::TestConservationBudget` | `docs/reports/conservation_budget.md` |
| REQ-T06 | solver_transport | VC-T06 | Test | ci | `tests/test_solver_transport.py::TestVExt`<br>`tests/test_solver_transport.py::TestStableDt::test_v_ext_enters_the_bound`<br>`tests/test_solver_transport.py::TestAdvection::test_v_ext_drifts_a_pulse_at_its_velocity` | - |
| REQ-T06 | solver_transport | VC-T06-I | Inspection | review | - | `docs/REVIEW_POLICY.md`<br>`CLAUDE.md` |
| REQ-T07 | scalar_scheme, solver_transport | VAL-003 | Test | ci | `tests/test_diffusion.py` | - |
| REQ-T08 | scalar_scheme, solver_transport | VAL-004 | Test | ci | `tests/test_advection.py` | - |
| REQ-T09 | boundary_concentration, particles | VAL-010 | Test | ci | `tests/test_particles.py::TestDepositionVelocityValidation` | - |
| REQ-T10 | boundary_concentration, particles | VAL-011 | Test | ci | `tests/test_particles.py::TestHepaEfficiencyValidation` | - |
| REQ-T11 | solver_transport | VAL-012 | Test | ci | `tests/test_constancy.py` | - |
| REQ-T12 | scalar_scheme, solver_transport | VAL-004 | Test | ci | `tests/test_advection.py` | - |
| REQ-T12 | scalar_scheme, solver_transport | VAL-013 | Test | ci | `tests/test_smith_hutton.py` | - |
| REQ-T12 | scalar_scheme, solver_transport | VAL-014 | Test | ci | `tests/test_sealed_box.py` | - |
| REQ-T12 | scalar_scheme, solver_transport | VC-T12-2 | Test | ci | `tests/test_scalar_scheme.py::TestPositivity`<br>`tests/test_scalar_scheme.py::TestConjugateGradient::test_the_transport_solver_asks_for_jacobi`<br>`tests/test_solver_transport.py::TestSettlingAndDeposition::test_the_deposition_sink_is_implicit_so_a_thin_cell_cannot_go_negative` | - |
| REQ-T13 | solver_transport | VAL-007 | Test | ci | `tests/test_conservation.py` | - |
| REQ-T13 | solver_transport | VAL-012 | Test | ci | `tests/test_constancy.py` | - |
| REQ-T13 | solver_transport | VAL-013 | Test | ci | `tests/test_smith_hutton.py` | - |
| REQ-T13 | solver_transport | VC-T13 | Test | ci | `tests/test_scalar_scheme.py::TestPiecewiseDiffusivity`<br>`tests/test_solver_transport.py::TestEddyViscosityFaceRule`<br>`tests/test_solver_transport.py::TestEddyViscosityRefusals`<br>`tests/test_solver_transport.py::TestEddyViscosityPositivity`<br>`tests/test_solver_transport.py::TestEddyViscosityNoneAndZero`<br>`tests/test_solver_transport.py::TestEddyViscosityIsADiffusivity` | - |
| REQ-T14 | solver_transport | VAL-024 | Test | ci | `tests/test_line_source.py::TestVal024`<br>`tests/test_line_source.py::TestCriterion`<br>`tests/test_line_source.py::TestReaders`<br>`tests/test_line_source.py::TestReferenceData` | - |
| REQ-T14 | solver_transport | VAL-024-R | Test | machineOfRecord | `tests/test_line_source.py::TestHarnessRow` | `benchmarks/results.jsonl#val024_280x50`<br>`benchmarks/results.jsonl#val024_560x100`<br>`docs/reports/phase5_alert_system_report.md` |
| REQ-T15 | boundary_concentration, scalar_scheme, solver_transport | VC-D14-1 | Test | ci | `tests/test_solver_transport.py::TestVents`<br>`tests/test_solver_transport.py::test_the_budget_books_every_vent_orientation_in_and_out`<br>`tests/test_solver_transport.py::TestVentConditionRefusals`<br>`tests/test_solver_transport.py::TestStretchedRecirculation`<br>`tests/test_boundary_concentration.py::TestVents`<br>`tests/test_scalar_scheme.py::test_a_vent_face_carries_the_inflow_in_and_the_room_cell_out` | - |
| REQ-T16 | time_integration | VC-D14-2 | Test | ci | `tests/test_time_integration.py::TestDoor::test_the_hand_over_carries_the_fields_and_budgets_unchanged`<br>`tests/test_time_integration.py::TestDoor::test_two_states_solved_the_second_warm_and_reused` | - |
| REQ-T17 | solver_transport, time_integration | VC-D14-3 | Test | ci | `tests/test_time_integration.py::TestTransportOnly::test_the_source_enters_the_source_slot_for_its_duration`<br>`tests/test_solver_transport.py::TestSources` | - |
| REQ-T18 | io_manager, time_integration | VC-D14-4 | Test | ci | `tests/test_time_integration.py::TestCleanOut::test_frames_and_budgets`<br>`tests/test_time_integration.py::TestTransportOnly::test_end_to_end_on_the_kept_state`<br>`tests/test_time_integration.py::TestTransportOnly::test_a_run_without_sensors_writes_its_frames_and_no_readings`<br>`tests/test_alert_latency.py::TestScenarioRun::test_the_series_has_every_step_and_the_monitor_saw_each`<br>`tests/test_io_manager.py::TestFrames::test_sensor_readings_are_appended_and_read_back` | - |
| REQ-T19 | io_manager, time_integration | VC-D14-5 | Test | ci | `tests/test_time_integration.py::TestRestart`<br>`tests/test_io_manager.py::TestMarchRestart`<br>`tests/test_io_manager.py::TestCheckpoints::test_the_march_checkpoint_is_what_was_written` | - |
| REQ-T20 | io_manager | VC-D14-6 | Test | ci | `tests/test_io_manager.py::TestCrashSafety`<br>`tests/test_io_manager.py::TestCheckpoints::test_the_two_checkpoints_keep_each_other` | - |
| REQ-T21 | io_manager | VC-D14-7 | Test | ci | `tests/test_io_manager.py::TestRestartRefusals`<br>`tests/test_io_manager.py::TestRestartHash` | - |
| REQ-T22 | io_manager | VC-D14-8 | Test | ci | `tests/test_io_manager.py::TestFrames::test_discard_after_keeps_what_the_checkpoint_covers`<br>`tests/test_io_manager.py::TestSweepCounts::test_discard_after_trims_the_counts_with_the_readings`<br>`tests/test_io_manager.py::TestSweepCounts::test_discard_march_drops_the_counts`<br>`tests/test_io_manager.py::TestAlerts::test_the_discards`<br>`tests/test_io_manager.py::TestArrival::test_the_discards`<br>`tests/test_io_manager.py::TestRecovery::test_discards_leave_it_alone` | - |
| REQ-T23 | io_manager, time_integration | VC-D14-9 | Test | ci | `tests/test_time_integration.py::TestRecoveryTracker`<br>`tests/test_time_integration.py::TestCleanOut`<br>`tests/test_io_manager.py::TestRecovery` | - |
| REQ-T24 | io_manager, time_integration | VC-D18-1 | Test | ci | `tests/test_io_manager.py::TestSweepCounts`<br>`tests/test_time_integration.py::TestSweepCounts` | - |
| REQ-U01 | decision_page | VC-U01 | Inspection | review | - | `docs/reports/probe113/records/browser_file.json`<br>`docs/reports/probe113/default_state.png` |
| REQ-U02 | decision_page | VC-U02 | Inspection | review | - | `docs/reports/probe113/default_state.png` |
| REQ-U03 | decision_page | VC-U03 | Test | machineOfRecord | `tests/test_decision_page.py::TestWhatThePageShows`<br>`tests/test_decision_page.py::TestSizesOutsideTheRecords`<br>`tests/test_decision_page.py::TestNoAnswerFromAnInputItCannotUse`<br>`tests/test_decision_page.py::TestTracingBelowTheRecords`<br>`tests/test_decision_page.py::TestFiredSensorsNeedTimes`<br>`tests/test_decision_page.py::TestTheEdgesOfTheRules`<br>`tests/test_decision_page.py::TestParity::test_every_answer_is_the_references` | `docs/reports/phase7_decision_page.md` |
| REQ-U04 | decision_page | VC-U04 | Demonstration | review | - | `docs/reports/probe113/records/browser_file.json`<br>`docs/reports/probe113/records/browser_served.json` |
| OBL-A01-1 | monitor | VC-A01-1 | Test | ci | `tests/test_alert_latency.py::TestPlantedSeries`<br>`tests/test_monitor.py::TestUpdate` | - |
| OBL-A01-2 | monitor | VC-A01-2 | Test | ci | `tests/test_monitor.py::TestUpdateFromReadings`<br>`tests/test_monitor.py::TestUpdateFromChunk` | - |
| OBL-A02-1 | monitor | VC-A02-1 | Test | ci | `tests/test_time_integration.py::TestSensorsAndInputs::test_a_sensor_on_a_face_reads_the_cell_below_and_left_of_it`<br>`tests/test_time_integration.py::TestSensorsAndInputs::test_a_face_that_rounds_below_its_sensor_is_still_the_sensors_face`<br>`tests/test_time_integration.py::TestSensorsAndInputs::test_a_sensor_in_a_solid_cell_is_refused`<br>`tests/test_monitor.py::TestConstruction::test_each_sensor_reads_the_cell_of_sensor_cells` | - |
| OBL-A03-1 | monitor, time_integration | VC-A03-1 | Test | ci | `tests/test_cumulative_counting.py::TestChannels`<br>`tests/test_cumulative_counting.py::TestMonitorOnTheSum`<br>`tests/test_cumulative_counting.py::TestMapsAndRecoveryOnTheSum` | - |
| OBL-A03-2 | io_manager, monitor | VC-A03-2 | Test | ci | `tests/test_io_manager.py::TestCountingMarks`<br>`tests/test_cumulative_counting.py::TestRecords`<br>`tests/test_time_integration.py::TestArrivalMaps::test_a_per_class_checkpoint_refuses_the_restart` | - |
| OBL-A04-1 | monitor | VC-A04-1 | Test | ci | `tests/test_monitor.py::TestLatencies`<br>`tests/test_monitor.py::TestArrivalTracker::test_the_maps_and_the_monitor_agree_at_the_sensors_to_the_step`<br>`tests/test_time_integration.py::TestArrivalMaps::test_the_sensors_latencies_from_the_map_equal_the_monitors` | - |
| OBL-A04-2 | monitor | VC-A04-2 | Test | ci | `tests/test_monitor.py::TestContaminatingEvents` | - |
| OBL-A04-3 | monitor, time_integration | VC-A04-3 | Test | ci | `tests/test_time_integration.py::TestArrivalMaps::test_the_maps_are_the_rule_on_every_steps_fields`<br>`tests/test_time_integration.py::TestArrivalMaps::test_a_restart_across_a_partly_filled_map_is_the_uninterrupted_run`<br>`tests/test_time_integration.py::TestArrivalMaps::test_a_restart_rewrites_the_maps_from_its_checkpoint_at_once`<br>`tests/test_time_integration.py::TestArrivalMaps::test_every_run_has_maps_and_no_sensors_no_latencies`<br>`tests/test_monitor.py::TestArrivalTracker::test_a_restored_tracker_continues_bitwise` | - |
| OBL-A06-1 | monitor, time_integration | VC-A06-1 | Test | ci | `tests/test_alert_latency.py::TestScenarioRun::test_the_fields_are_read_only_and_unchanged_across_every_update`<br>`tests/test_alert_latency.py::TestPlantedSeries::test_a_writeable_field_is_left_bitwise_as_it_was`<br>`tests/test_monitor.py::TestArrivalTracker::test_update_leaves_a_writeable_field_bitwise_as_it_was` | - |
| OBL-N01-1 | time_integration | VC-N01-1 | Test | ci | `tests/test_time_integration.py::TestPlan`<br>`tests/test_time_integration.py::TestDoor::test_every_interval_is_divided_and_every_switch_is_a_step` | - |
| OBL-S12.1-1 | boundary_concentration | VC-S12.1-1 | Test | ci | `tests/test_boundary_concentration.py::test_both_layers_agree_on_which_faces_are_inlets`<br>`tests/test_boundary_concentration.py::test_the_cavity_lid_is_a_ceiling_to_the_scalar_layer` | - |
| OBL-S15-1 | scalar_scheme | VC-S15-1 | Test | ci | `tests/test_scalar_scheme.py::TestHeldCells`<br>`tests/test_scalar_scheme.py::TestConjugateGradient::test_a_held_cell_keeps_its_value_exactly`<br>`tests/test_scalar_scheme.py::TestConjugateGradient::test_the_cap_is_honoured_and_falls_back`<br>`tests/test_scalar_scheme.py::TestConjugateGradient::test_a_negative_converged_cg_value_falls_back_to_jacobi_from_c_star`<br>`tests/test_scalar_scheme.py::TestConjugateGradient::test_a_zero_converged_cg_value_falls_back_too` | - |
| OBL-S16-1 | solver_transport | VC-S16-1 | Test | ci | `tests/test_solver_transport.py::TestEddyViscosityNoneAndZero` | - |
| OBL-T01-1 | solver_transport | VC-T01-1 | Test | ci | `tests/test_solver_transport.py::TestArgumentChecks::test_the_input_field_is_not_modified_and_the_output_is_fresh`<br>`tests/test_solver_transport.py::TestWithTheRealBoundaryLayer::test_solid_cells_are_zero_after_a_step_and_carry_no_flux` | - |
| OBL-T01-2 | boundary_concentration, solver_transport | VC-T01-2 | Test | ci | `tests/test_solver_transport.py::TestAdvection::test_a_domain_face_behind_an_edge_obstacle_carries_no_flux`<br>`tests/test_solver_transport.py::TestWithTheRealBoundaryLayer::test_solid_cells_are_zero_after_a_step_and_carry_no_flux`<br>`tests/test_boundary_concentration.py::TestSolidEdgeCells` | - |
| OBL-T01-3 | scalar_scheme, solver_transport | VC-T01-3 | Test | ci | `tests/test_solver_transport.py::TestAdvection::test_an_inlet_carries_its_concentration_and_the_budget_books_it`<br>`tests/test_solver_transport.py::TestAdvection::test_an_outflow_face_carries_the_upwind_cell_and_the_budget_books_it`<br>`tests/test_solver_transport.py::TestAdvection::test_the_inlet_value_is_the_far_node_of_the_first_interior_face`<br>`tests/test_solver_transport.py::TestAdvection::test_a_far_node_inside_an_obstacle_reads_as_the_upstream_value` | - |
| OBL-T01-4 | solver_transport | VC-T01-4 | Test | ci | `tests/test_diffusion.py`<br>`tests/test_constancy.py` | - |
| OBL-T01-5 | boundary_concentration, solver_transport | VC-T01-5 | Test | ci | `tests/test_solver_transport.py::TestConstruction::test_conditions_of_the_wrong_shape_are_refused`<br>`tests/test_solver_transport.py::TestArgumentChecks::test_conditions_of_a_dtype_the_contract_does_not_name_are_refused`<br>`tests/test_solver_transport.py::TestArgumentChecks::test_conditions_with_a_nan_or_a_negative_deposition_are_refused`<br>`tests/test_boundary_concentration.py::TestSynthetic::test_every_array_has_the_documented_shape_dtype_and_is_read_only` | - |
| OBL-T03-1 | solver_transport | VC-T03-1 | Test | ci | `tests/test_solver_transport.py::TestSettlingAndDeposition` | - |
| OBL-T03-2 | boundary_concentration | VC-T03-2 | Test | ci | `tests/test_boundary_concentration.py::TestSynthetic::test_settling_mask_excludes_the_domain_top_and_bottom_and_the_obstacle`<br>`tests/test_boundary_concentration.py::TestProduct::test_floor_returns_carry_nothing_in_and_do_not_settle` | - |
| OBL-T05-1 | solver_transport | VC-T05-1 | Test | ci | `tests/test_conservation_budget.py::TestSolverBudget::test_each_step_books_its_leftover_and_the_budget_closes`<br>`tests/test_conservation_budget.py::TestMassBudgetLeftover`<br>`tests/test_solver_transport.py::TestWithTheRealBoundaryLayer::test_the_budget_closes_with_everything_on_over_an_arbitrary_field` | - |
| OBL-T05-2 | solver_transport | VC-T05-2 | Test | ci | `tests/test_conservation_budget.py::TestSolverBudget::test_each_step_s_leftover_is_within_its_share`<br>`tests/test_conservation_budget.py::TestSolverBudget::test_the_share_made_the_solve_take_more_sweeps`<br>`tests/test_conservation_budget.py::TestSolverBudget::test_the_first_release_step_gets_a_share_with_its_own_source_in_the_supply`<br>`tests/test_time_integration.py::TestConservationBudget::test_every_steps_leftover_is_within_its_share_and_the_bound_holds` | - |
| OBL-T05-3 | solver_transport, time_integration | VC-T05-3 | Test | ci | `tests/test_conservation_budget.py::TestSolverBudget::test_the_refusal_fires_when_the_accumulated_leftover_reaches_the_limit`<br>`tests/test_conservation_budget.py::TestSolverBudget::test_the_refusal_reads_the_supply_not_the_content`<br>`tests/test_time_integration.py::TestConservationBudget::test_a_breach_exits_1_and_leaves_the_checkpoint` | - |
| OBL-T05-4 | scalar_scheme | VC-T05-4 | Test | ci | `tests/test_conservation_budget.py::TestLeftover`<br>`tests/test_conservation_budget.py::TestWithoutTheBound` | - |
| OBL-T05-5 | solver_transport, time_integration | VC-T05-5 | Test | ci | `tests/test_solver_transport.py::TestRestoreBudgets`<br>`tests/test_conservation_budget.py::TestMassBudgetLeftover::test_a_restore_with_an_unknown_leftover_is_refused`<br>`tests/test_time_integration.py::TestConservationBudget::test_a_restart_carries_the_accumulated_leftover`<br>`tests/test_time_integration.py::TestConservationBudget::test_an_older_run_file_reads_and_its_restart_is_refused` | - |
| OBL-T05-6 | solver_transport | VC-T05-6 | Test | ci | `tests/test_solver_transport.py::TestArgumentChecks::test_a_nan_face_velocity_is_refused_before_any_arithmetic`<br>`tests/test_solver_transport.py::TestEddyViscosityRefusals::test_a_bad_field_is_refused_and_the_budget_untouched` | - |
| OBL-T05-7 | io_manager | VC-T05-7 | Test | ci | `tests/test_io_manager.py::TestFrames::test_what_is_written_is_what_is_read`<br>`tests/test_io_manager.py::TestFrames::test_an_unknown_leftover_is_stored_and_read_back_as_unknown` | - |
| OBL-T09-1 | boundary_concentration | VC-T09-1 | Test | ci | `tests/test_boundary_concentration.py::TestSynthetic::test_obstacle_and_edge_faces_take_the_surface_their_normal_gives`<br>`tests/test_boundary_concentration.py::TestSynthetic::test_deposition_surface_override_reaches_exactly_the_overridden_faces`<br>`tests/test_boundary_concentration.py::TestSynthetic::test_classes_differ_only_where_deposition_depends_on_the_class`<br>`tests/test_solver_transport.py::TestWithTheRealBoundaryLayer::test_obstacle_faces_are_booked_as_obstacle_and_domain_faces_by_surface` | - |
| OBL-T09-2 | particles, solver_transport | VC-T09-2 | Test | ci | `tests/test_particles.py::TestParticlePhysicsUnit::test_all_settling_positive`<br>`tests/test_particles.py::TestParticlePhysicsUnit::test_deposition_all_positive`<br>`tests/test_particles.py::TestParticlePhysicsUnit::test_deposition_floor_greater_than_wall`<br>`tests/test_solver_transport.py::TestSettlingAndDeposition::test_the_floor_removes_once_and_the_floor_row_is_stationary` | - |
| OBL-T10-1 | boundary_concentration | VC-T10-1 | Test | ci | `tests/test_boundary_concentration.py::TestProduct::test_a_filtered_supply_carries_the_value_times_one_minus_its_efficiency`<br>`tests/test_boundary_concentration.py::TestProduct::test_clean_supply_carries_nothing_in`<br>`tests/test_boundary_concentration.py::TestSynthetic::test_inflow_is_zero_everywhere_with_no_concentration_key` | - |
| OBL-T12-1 | scalar_scheme | VC-T12-1 | Test | ci | `tests/test_solver_transport.py::TestLimiter`<br>`tests/test_scalar_scheme.py::TestUniformField` | - |
| OBL-T12-2 | scalar_scheme, solver_transport | VC-T12-2 | Test | ci | `tests/test_scalar_scheme.py::TestPositivity`<br>`tests/test_scalar_scheme.py::TestConjugateGradient::test_the_transport_solver_asks_for_jacobi`<br>`tests/test_solver_transport.py::TestSettlingAndDeposition::test_the_deposition_sink_is_implicit_so_a_thin_cell_cannot_go_negative` | - |
| OBL-V01-1 | io_manager, solver_transport | VC-V01-1 | Test | ci | `tests/test_solver_transport.py::TestFieldHistory`<br>`tests/test_io_manager.py::TestFrames::test_what_is_written_is_what_is_read` | - |

## Verification cases

| Case | What it shows | Verifies |
|---|---|---|
| VAL-003 | Pure diffusion of a Gaussian against the heat kernel: the relative L2 error below 1%. | REQ-T01, REQ-T04, REQ-T07 |
| VAL-004 | A pulse advected in an oblique channel and in a rotating flow: the peak, the shape and the centroid kept, and no cell below zero. | REQ-T01, REQ-T08, REQ-T12 |
| VAL-005 | The Stokes settling velocity of every class within 0.1% of the analytical value. | REQ-T03 |
| VAL-006 | The Brownian diffusion coefficient of every class within 0.1% of the analytical value. | REQ-T04 |
| VAL-007 | The solver's own budget closes on an arbitrary face field and on the VAL-001 faces, with and without an eddy viscosity field. | REQ-T05, REQ-T13 |
| VAL-009 | The alert's step is the crossing step, and the fields the monitor reads are not writeable and are unchanged across every update of a run. | REQ-A06 |
| VAL-010 | The deposition velocity by surface within 0.1% of the analytical values. | REQ-T09 |
| VAL-011 | The HEPA efficiency's interpolation within 0.1% of the algebraic reference. | REQ-T10 |
| VAL-012 | A uniform field stays uniform to the bound the stopping rule's imbalance sets, with and without an eddy viscosity field. | REQ-T11, REQ-T13 |
| VAL-013 | The Smith and Hutton case stays within its inlet's bounds at every step, with and without an eddy viscosity field; the unlimited face value breaks them. | REQ-T12, REQ-T13 |
| VAL-014 | A sealed box loses mass at the settling velocity over its height; the increment on the floor face breaks the line. | REQ-T03, REQ-T12 |
| VAL-024 | A line source in decaying grid turbulence: the plume's width within 20% of the measured one at 20 and 50 mesh lengths on 280x50, with the readers, the allowances, the digitised data and the planted defects. | REQ-T14 |
| VAL-024-R | The same comparison on the harness rows of 280x50 and 560x100, run on the machine of record and stored with the benchmarks. | REQ-T14 |
| VC-A01-1 | The tests that pin OBL-A01-1. | OBL-A01-1 |
| VC-A01-2 | The tests that pin OBL-A01-2. | OBL-A01-2 |
| VC-A02-1 | The tests that pin OBL-A02-1. | OBL-A02-1 |
| VC-A03-1 | The tests that pin OBL-A03-1. | OBL-A03-1 |
| VC-A03-2 | The tests that pin OBL-A03-2. | OBL-A03-2 |
| VC-A04-1 | The tests that pin OBL-A04-1. | OBL-A04-1 |
| VC-A04-2 | The tests that pin OBL-A04-2. | OBL-A04-2 |
| VC-A04-3 | The tests that pin OBL-A04-3. | OBL-A04-3 |
| VC-A06-1 | The tests that pin OBL-A06-1. | OBL-A06-1 |
| VC-A06-I | Architecture review: the monitor reads concentration fields and holds no reference it writes through. | REQ-A06 |
| VC-D01 | The batch on 80x30: the zero background and its refusal, the lattice's exclusions, linearity at two release sizes, a spot equal to a direct run of the same release, the resume after a kill between and during spots, and the batch file against the release record's contract. | REQ-D01 |
| VC-D01-I | The release record's contract in the model (CFD_Interfaces::ReleaseRecord), read by the reviewer in its generated form; prompt 113's page reads it. | REQ-D01 |
| VC-D02 | Detection at, just below and just above the floor; the default floor's arithmetic; the first time a level is reached against the frames scanned, and between levels against the stated interpolation. | REQ-D02 |
| VC-D03 | Coverage with weights and a budget against an independent count on synthetic records and on the 80x30 batch. | REQ-D03 |
| VC-D04 | The greedy against every addition scored by brute force, and its tie to the lowest index. | REQ-D04 |
| VC-D05 | A known release recovered in the consistent set, the set against a search over release times, and the plant that ignores the silent sensors. | REQ-D05 |
| VC-D06 | The clean time against an independent scan of a stored room maximum series, with the hold. | REQ-D06 |
| VC-D07 | The page's parity with the reference in Node: every answer of a fixed set of states equal within 1e-9 absolute and 1e-12 relative on each room's 80x30 trial data (prompt 114: the purpose-built and the adapted room), time budgets taken from the records among them, each of seven plants in the page (a weight dropped, the silent sensors ignored, the hold ignored, a level one rung off, the budget ignored in coverage and in greedy, the hold ignored in the comparison's measures) and one in the converter failing on each room; and no network address in the page's files. The product's data, the same states, is recorded in docs/reports/probe113 and docs/reports/probe114. | REQ-D07 |
| VC-D08 | Two rooms' records read by the reference and the page (prompt 114): each room's comparison measures (the best layout's share for each count from 1 to 8, each spot's clean time against the room's own class limit, the spots never above it, the shares never above it, not shown clean and clean within each stated time, the median) equal the reference's within VC-D07's tolerance on each room's 80x30 trial, with the plant of the comparison's hold failing; and the page, run in the stand-in on both rooms, showing each room's own answers, defaults and assumptions after a switch and back, and the comparison's tables and sentence made from the reference's measures on each room. The page's tests run on the trials in CI and on the product's purpose-built records on the machine of record, where the report holds their results. | REQ-D08 |
| VC-D08-I | The page names each room's class beside its answers and in the comparison's heads, read by the reviewer in the screenshots of the two rooms and the comparison. | REQ-D08 |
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
| VC-S12.1-1 | The tests that pin OBL-S12.1-1. | OBL-S12.1-1 |
| VC-S15-1 | The tests that pin OBL-S15-1. | OBL-S15-1 |
| VC-S16-1 | The tests that pin OBL-S16-1. | OBL-S16-1 |
| VC-T01-1 | The tests that pin OBL-T01-1. | OBL-T01-1 |
| VC-T01-2 | The tests that pin OBL-T01-2. | OBL-T01-2 |
| VC-T01-3 | The tests that pin OBL-T01-3. | OBL-T01-3 |
| VC-T01-4 | The tests that pin OBL-T01-4. | OBL-T01-4 |
| VC-T01-5 | The tests that pin OBL-T01-5. | OBL-T01-5 |
| VC-T02 | The configuration and the particle physics carry the five sizes 0.1, 0.3, 0.5, 1.0 and 5.0 um. | REQ-T02 |
| VC-T03-1 | The tests that pin OBL-T03-1. | OBL-T03-1, REQ-T03 |
| VC-T03-2 | The tests that pin OBL-T03-2. | OBL-T03-2 |
| VC-T05 | The leftover's booking, each step's share and the refusal, on the scheme, the solver and a run's window spanning a release. | REQ-T05 |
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
| VC-U01 | Each answer's sentence read against the reference's value for the page's default state, by a reader who did not build the page: the sentences as a browser showed them, and the screenshot of the default state. | REQ-U01 |
| VC-U02 | Every input that sets an answer shown beside the answers with its value, its default and the default's source, in the screenshot of the default state. | REQ-U02 |
| VC-U03 | The words the page shows, read from the page running in a stand-in for the browser's document (tests/js/page.mjs) and compared with text made from the batch file and the configuration files: a capped spot not shown clean within the run and only the bound its run confirms, its end less the hold (prompt 114, "longer than" before it); a release size outside the records' range, a traced range reaching outside it, and a level below the ladder each refused in words with no number from the records; and an input no answer can use shown as no answer, with a visible message naming it. Each test of these classes runs on the two rooms' 80x30 trials in CI ([trial], [adapted]) and on the product's records on the machine of record ([product]); the product runs skip in CI, so the case is marked as run on the machine of record, where the reconciliation reads a failure of any run and the report holds the product's results. | REQ-U03 |
| VC-U04 | The page opened in Chrome with its networking refused, double-clicked from its folder and served from a local static server, and every control timed from its change to the next frame painted, on Alex's machine. | REQ-U04 |
| VC-V01-1 | The tests that pin OBL-V01-1. | OBL-V01-1 |
