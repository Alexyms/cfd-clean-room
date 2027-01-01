<!-- GENERATED from System-model/*.sysml (model hash a540df1ba47fa766). Do not edit by hand. -->
# Dependency matrix

- Model: `System-model/` (00_types.sysml, 01_context.sysml, 02_interfaces.sysml, 03_architecture.sysml, 03_logical.sysml, 04_behavior.sysml, 05_requirements.sysml, 06_verification.sysml, 07_views.sysml)
- Model hash: `a540df1ba47fa766`
- Regenerate: `scripts/sysml.ps1 all` (Windows) or `bash scripts/sysml_wsl.sh all` (WSL2)

Rows provide, columns consume. From the interfaces and dependencies of `CFD_Architecture::CleanRoomSimulation`.

| Provider \ Consumer | boundary_concentration | boundary_registry | boundary_staggered | boundary_vents | config | constants | core_backend | cpu_core | decision_page | decision_reference | device_core | device_lock | forces | io_manager | march_records | mesh | momentum | monitor | multigrid | page_data | particles | placement | pressure | quick_estimate | release_batch | release_batch_runner | room_states | run_scenario | scalar_scheme | scenarios | site_data | site_figures | solver_staggered | solver_transport | staggered | stopping | time_integration | turbulence | visual_frames | visualize |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **boundary_concentration** | -- |  |  |  |  |  | (dependency) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  | (dependency) |  |  |  | ConcentrationConditionsContract |  |  |  |  |  |  |
| **boundary_registry** | CoverageContract | -- | CoverageContract | CoverageContract |  |  | CoverageContract |  |  |  |  |  |  |  |  |  |  |  |  |  |  | CoverageContract |  | (dependency) |  |  |  |  |  | (dependency) |  |  |  |  |  |  |  | CoverageContract |  |  |
| **boundary_staggered** |  |  | -- |  |  |  | (dependency) |  |  |  |  |  |  |  |  |  | VelocityConditionsContract |  |  |  |  |  | VelocityConditionsContract |  |  |  |  |  |  |  |  | (dependency) | VelocityConditionsContract |  |  |  | (dependency) | VelocityConditionsContract |  |  |
| **boundary_vents** | VelocityConditionsContract |  | VelocityConditionsContract | -- |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  | (dependency) |  |  |  |  |  | (dependency) |  |  |  |  |  |  |  | VelocityConditionsContract |  |  |
| **config** | ConfigurationContract | ConfigurationContract | ConfigurationContract | ConfigurationContract | -- |  | ConfigurationContract |  |  |  |  |  | ConfigurationContract |  |  | ConfigurationContract | ConfigurationContract | ConfigurationContract |  | ConfigurationContract | ConfigurationContract | ConfigurationContract | ConfigurationContract | ConfigurationContract | ConfigurationContract |  | ConfigurationContract | ConfigurationContract |  | ConfigurationContract | ConfigurationContract | ConfigurationContract | ConfigurationContract | ConfigurationContract | ConfigurationContract |  | ConfigurationContract | ConfigurationContract | ConfigurationContract |  |
| **constants** |  |  |  |  |  | -- |  |  |  |  |  |  |  |  |  |  |  |  |  |  | ConstantsContract |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| **core_backend** |  |  |  |  |  |  | -- |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  | (dependency) |  |  |  |  |  |  |  |  | (dependency) |  |  |  |
| **cpu_core** |  |  |  |  |  |  | (dependency) | -- |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| **decision_page** |  |  |  |  |  |  |  |  | -- |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| **decision_reference** |  |  |  |  |  |  |  |  | (dependency) | -- |  |  |  |  |  |  |  |  |  | (dependency) |  |  |  |  |  |  |  |  |  |  | (dependency) | (dependency) |  |  |  |  |  |  |  |  |
| **device_core** |  |  |  |  |  |  | (dependency) |  |  |  | -- |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| **device_lock** |  |  |  |  |  |  |  |  |  |  |  | -- |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  | (dependency) |  |  |  |  |  |  |  |  |  |  |  |  |
| **forces** |  |  |  |  |  |  |  |  |  |  |  |  | -- |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  | ObstacleForceContract |  |  |  |
| **io_manager** |  |  |  |  |  |  | (dependency) |  |  |  |  |  |  | -- |  |  |  |  |  |  |  | (dependency) |  | (dependency) | (dependency) |  | (dependency) | (dependency) |  |  | (dependency) | (dependency) |  |  |  |  |  |  | (dependency) |  |
| **march_records** |  |  |  |  |  |  | (dependency) |  |  |  |  |  |  |  | -- |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  | (dependency) |  |  |  |
| **mesh** | GridContract |  | GridContract | GridContract |  |  | GridContract |  |  |  |  |  | GridContract |  |  | -- | GridContract | GridContract |  | GridContract |  | GridContract | GridContract | GridContract | GridContract |  | GridContract |  | GridContract | GridContract | GridContract | GridContract | GridContract | GridContract | GridContract |  | GridContract | GridContract | GridContract |  |
| **momentum** |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  | -- |  |  |  |  |  | (dependency) |  |  |  |  |  | (dependency) |  |  |  | (dependency) |  |  |  |  |  |  |  |
| **monitor** |  |  |  |  |  |  | (dependency) |  |  |  |  |  |  | ArrivalRecordContract | (dependency) |  |  | -- |  |  |  | (dependency) |  |  | (dependency) |  |  | (dependency) |  |  |  |  |  |  |  |  | SensorRecordContract |  | (dependency) |  |
| **multigrid** |  |  |  |  |  |  | (dependency) |  |  |  |  |  |  |  |  |  |  |  | -- |  |  |  | (dependency) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| **page_data** |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  | -- |  |  |  |  |  |  |  |  |  |  | (dependency) | (dependency) |  |  |  |  |  |  |  |  |
| **particles** | ParticlePropertiesContract |  |  |  |  |  | (dependency) |  |  |  |  |  |  |  |  |  |  |  |  |  | -- |  |  |  |  |  |  |  |  | (dependency) |  |  |  | ParticlePropertiesContract |  |  | (dependency) |  |  |  |
| **placement** |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  | (dependency) |  | -- |  |  | (dependency) |  |  |  |  |  |  |  |  |  |  |  |  |  | (dependency) |  |
| **pressure** |  |  |  |  |  |  | (dependency) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  | -- |  |  |  |  |  |  |  |  | (dependency) | (dependency) |  |  |  |  |  |  |  |
| **quick_estimate** |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  | -- |  |  | (dependency) |  |  |  |  |  |  |  |  |  |  |  |  |  |
| **release_batch** |  |  |  |  |  |  |  |  | ReleaseRecordContract | ReleaseRecordContract |  |  |  |  |  |  |  |  |  | ReleaseRecordContract |  |  |  | (dependency) | -- | (dependency) | (dependency) |  |  |  | ReleaseRecordContract | ReleaseRecordContract |  |  |  |  |  |  |  |  |
| **release_batch_runner** |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  | -- |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| **room_states** |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  | -- |  |  |  |  |  |  |  |  |  |  |  |  |  |
| **run_scenario** |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  | -- |  |  |  |  |  |  |  |  |  |  |  |  |
| **scalar_scheme** |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  | -- |  |  |  |  | ScalarSchemeContract |  |  |  | ScalarSchemeContract |  |  |
| **scenarios** |  |  |  |  |  |  | (dependency) |  |  |  |  |  |  |  |  |  |  |  |  |  |  | (dependency) |  | (dependency) | (dependency) |  | (dependency) |  |  | -- |  |  |  |  |  |  | IntervalPlanContract |  | (dependency) |  |
| **site_data** |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  | -- |  |  |  |  |  |  |  |  |  |
| **site_figures** |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  | (dependency) | -- |  |  |  |  |  |  |  |  |
| **solver_staggered** | FlowStateContract |  |  |  |  |  | (dependency) |  |  |  |  |  |  | FlowStateContract |  |  |  |  |  |  |  |  |  |  |  |  | (dependency) | (dependency) |  |  |  | (dependency) | -- |  |  |  | FlowStateContract |  |  |  |
| **solver_transport** |  |  |  |  |  |  | (dependency) |  |  |  |  |  |  | BudgetContract | (dependency) |  |  |  |  |  |  |  |  |  |  |  |  | (dependency) |  |  |  |  |  | -- |  |  | TransportStepContract |  | (dependency) |  |
| **staggered** | LayoutContract |  | LayoutContract | LayoutContract |  |  | LayoutContract |  |  |  |  |  |  |  |  |  | LayoutContract |  |  |  |  | LayoutContract | LayoutContract |  |  |  |  |  |  |  |  |  | LayoutContract | LayoutContract | -- |  | LayoutContract | LayoutContract |  |  |
| **stopping** |  |  |  |  |  |  | (dependency) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  | (dependency) |  |  | -- |  |  |  |  |
| **time_integration** |  |  |  |  |  |  |  |  |  |  |  |  |  | TransportRecordsContract |  |  |  | ObservedFieldsContract |  |  |  |  |  |  |  |  |  | (dependency) |  |  |  |  |  |  |  |  | -- |  |  |  |
| **turbulence** |  |  |  |  |  |  | (dependency) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  | TurbulenceStateContract |  |  |  |  | -- |  |  |
| **visual_frames** |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  | -- | (dependency) |
| **visualize** |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  | -- |

## Connections

| Connection | Kind | Provider | Consumer | Contract |
|---|---|---|---|---|
| `backendReadsConcentrationFaces` | dependency | `boundary_concentration` | `core_backend` | The backend hands the core a class's ConcentrationFaces and Recirculation fields by name (set_interval) and the surface codes the budget books deposition to. No item of the design flows: the fields are read as the transport solver reads them. |
| `scenariosBuildConcentrationBoundary` | dependency | `boundary_concentration` | `scenarios` | The scenario manager builds the concentration boundary of each interval from the interval's boundary segments and hands it to the march, which hands its conditions to the transport solver. It reads none of them (prompt 118). |
| `conditionsToTransport` | interface | `boundary_concentration.conditionsOut` | `solver_transport.conditionsIn` | `ConcentrationConditionsContract` |
| `coverageToBoundary` | interface | `boundary_registry.coverageOut` | `boundary_concentration.coverageIn` | `CoverageContract` |
| `coverageToVelocityBoundary` | interface | `boundary_registry.coverageOut` | `boundary_staggered.coverageIn` | `CoverageContract` |
| `coverageToVents` | interface | `boundary_registry.coverageOut` | `boundary_vents.coverageIn` | `CoverageContract` |
| `coverageToCoreBackend` | interface | `boundary_registry.coverageOut` | `core_backend.coverageIn` | `CoverageContract` |
| `coverageToPlacement` | interface | `boundary_registry.coverageOut` | `placement.coverageIn` | `CoverageContract` |
| `quickEstimateBuildsTheRegistry` | dependency | `boundary_registry` | `quick_estimate` | It builds the state's boundary registry and hands it to the vents' runs. It reads no coverage itself, so no item flows to it. |
| `scenariosBuildTheRegistry` | dependency | `boundary_registry` | `scenarios` | The scenario manager builds each interval's boundary registry from the interval's configuration and hands it to the vents' runs and to the concentration boundary. It reads no coverage itself, so no item flows to it (prompt 118). |
| `coverageToTurbulence` | interface | `boundary_registry.coverageOut` | `turbulence.coverageIn` | `CoverageContract` |
| `backendReadsVelocityBoundary` | dependency | `boundary_staggered` | `core_backend` | The backend reads a StaggeredBoundary's tangential conditions, outlet faces, wall faces and vents for the core's predictor, corrector and walls, in the edges' orders the core holds. A type and its methods, no item. |
| `conditionsToMomentum` | interface | `boundary_staggered.conditionsOut` | `momentum.conditionsIn` | `VelocityConditionsContract` |
| `conditionsToPressure` | interface | `boundary_staggered.conditionsOut` | `pressure.conditionsIn` | `VelocityConditionsContract` |
| `siteFiguresBuildTheBoundary` | dependency | `boundary_staggered` | `site_figures` | The pressure corrector is built on the room's velocity boundary (StaggeredBoundary), to read its flux scale. |
| `conditionsToFlowSolver` | interface | `boundary_staggered.conditionsOut` | `solver_staggered.conditionsIn` | `VelocityConditionsContract` |
| `marchBuildsTheVelocityBoundary` | dependency | `boundary_staggered` | `time_integration` | The march builds each interval's velocity boundary from the interval's configuration and hands it to the flow solver it builds. It reads no condition itself. |
| `conditionsToTurbulence` | interface | `boundary_staggered.conditionsOut` | `turbulence.conditionsIn` | `VelocityConditionsContract` |
| `ventsToConcentrationBoundary` | interface | `boundary_vents.conditionsOut` | `boundary_concentration.ventsIn` | `VelocityConditionsContract` |
| `ventsToVelocityBoundary` | interface | `boundary_vents.conditionsOut` | `boundary_staggered.ventsIn` | `VelocityConditionsContract` |
| `quickEstimateFindsTheFans` | dependency | `boundary_vents` | `quick_estimate` | A machine's fan returns the dust it draws at its discharge: the faces of each are the vents' runs (vent_runs). |
| `scenariosCheckTheVents` | dependency | `boundary_vents` | `scenarios` | The scenario manager derives each interval's vent faces once, to refuse a replacement vent that covers no face of the mesh before a run. It keeps nothing of them, so no item flows to it (prompt 118). |
| `ventsToTurbulence` | interface | `boundary_vents.conditionsOut` | `turbulence.ventsIn` | `VelocityConditionsContract` |
| `configToBoundary` | interface | `config.configOut` | `boundary_concentration.configIn` | `ConfigurationContract` |
| `configToRegistry` | interface | `config.configOut` | `boundary_registry.configIn` | `ConfigurationContract` |
| `configToVelocityBoundary` | interface | `config.configOut` | `boundary_staggered.configIn` | `ConfigurationContract` |
| `configToVents` | interface | `config.configOut` | `boundary_vents.configIn` | `ConfigurationContract` |
| `configToCoreBackend` | interface | `config.configOut` | `core_backend.configIn` | `ConfigurationContract` |
| `configToForces` | interface | `config.configOut` | `forces.configIn` | `ConfigurationContract` |
| `configToMesh` | interface | `config.configOut` | `mesh.configIn` | `ConfigurationContract` |
| `configToMomentum` | interface | `config.configOut` | `momentum.configIn` | `ConfigurationContract` |
| `configToMonitor` | interface | `config.configOut` | `monitor.configIn` | `ConfigurationContract` |
| `configToPageData` | interface | `config.configOut` | `page_data.configIn` | `ConfigurationContract` |
| `configToParticles` | interface | `config.configOut` | `particles.configIn` | `ConfigurationContract` |
| `configToPlacement` | interface | `config.configOut` | `placement.configIn` | `ConfigurationContract` |
| `configToPressure` | interface | `config.configOut` | `pressure.configIn` | `ConfigurationContract` |
| `configToQuickEstimate` | interface | `config.configOut` | `quick_estimate.configIn` | `ConfigurationContract` |
| `configToBatch` | interface | `config.configOut` | `release_batch.configIn` | `ConfigurationContract` |
| `configToRoomStates` | interface | `config.configOut` | `room_states.configIn` | `ConfigurationContract` |
| `configToRunner` | interface | `config.configOut` | `run_scenario.configIn` | `ConfigurationContract` |
| `configToScenarios` | interface | `config.configOut` | `scenarios.configIn` | `ConfigurationContract` |
| `configToSiteData` | interface | `config.configOut` | `site_data.configIn` | `ConfigurationContract` |
| `configToSiteFigures` | interface | `config.configOut` | `site_figures.configIn` | `ConfigurationContract` |
| `configToFlowSolver` | interface | `config.configOut` | `solver_staggered.configIn` | `ConfigurationContract` |
| `configToTransport` | interface | `config.configOut` | `solver_transport.configIn` | `ConfigurationContract` |
| `configToStaggered` | interface | `config.configOut` | `staggered.configIn` | `ConfigurationContract` |
| `configToMarch` | interface | `config.configOut` | `time_integration.configIn` | `ConfigurationContract` |
| `configToTurbulence` | interface | `config.configOut` | `turbulence.configIn` | `ConfigurationContract` |
| `configToFrames` | interface | `config.configOut` | `visual_frames.configIn` | `ConfigurationContract` |
| `constantsToParticles` | interface | `constants.constantsOut` | `particles.constantsIn` | `ConstantsContract` |
| `runnerRunsOnTheCore` | dependency | `core_backend` | `run_scenario` | The runner reads the device's error 719 from a child's failure (DEVICE_LOST_ERROR, device_error_number, PLACE_ATTR) to resume it, and sets the test-only fault (inject_device_fault). |
| `marchRunsOnTheCore` | dependency | `core_backend` | `time_integration` | The march composes the backend's CoreMarch into its CoreRun under a compiled backend, builds each steady solver through steady_solver and reads device_stages for the run file; each import is made inside the call that needs it, so the backend's import of the march's records and the march's of the backend form no cycle of a module's load. |
| `backendCallsTheCpuCore` | dependency | `cpu_core` | `core_backend` | The backend imports _cfdcore inside the functions that call it and builds the CPU core's modules from the reference's arguments (Grid2, ScalarScheme2, TransportSolver2, March2, MomentumPredictor2, PressureCorrector2, KEpsilon2, TurbulenceBoundary2, StoppingRule2, Flow2), handing them arrays and scalars and mapping the plain data and the statuses they return to the reference's types and exceptions. The binding is a compiled module, not a file under src/, so no import of the source graph shows this connection. |
| `pageFollowsReference` | dependency | `decision_reference` | `decision_page` | The page's answers equal the reference's on the same records, within a stated float tolerance (REQ-D07). |
| `pageDataReadsTheReference` | dependency | `decision_reference` | `page_data` | The converter reads the candidate rules the decision reference reads (candidate_rules, left_out; prompt 120), so the page and the reference leave out the same points. A function, no item. |
| `siteDataAsksTheReference` | dependency | `decision_reference` | `site_data` | A room's answers are the decision reference's (greedy, clean_times and its summaries). Functions, no item. |
| `siteFiguresAskTheReference` | dependency | `decision_reference` | `site_figures` | The figures are the decision reference's answers (coverage, greedy, clean_times, backtrack and their summaries). Functions, no item. |
| `backendCallsTheDevice` | dependency | `device_core` | `core_backend` | Under solver.backend cuda the backend builds the device's march (DeviceMarch2) and flow solve (DeviceFlow2 on the device's predictor, corrector, turbulence model and walls) through the same _cfdcore module, built with CFD_CORE_CUDA, and maps a _cfdcore.DeviceError to the place the run stood. No import of the source graph shows it, as for the CPU core. |
| `runnerHoldsTheDevice` | dependency | `device_lock` | `run_scenario` | A cuda run takes the device's lock before its child starts and hands the child the lock's file (DeviceLock, hold_for_device, INHERITED_FD_ENV): the DeviceClaim item. No contract of the model carries the claim, so this is a dependency. |
| `forcesToMarch` | interface | `forces.forcesOut` | `time_integration.forcesIn` | `ObstacleForceContract` |
| `backendWritesRunFiles` | dependency | `io_manager` | `core_backend` | The backend's march writes each batch's rows through the run's RunFile, as the reference's march writes them one by one. It reads no file of its own. |
| `placementReadsRunFiles` | dependency | `io_manager` | `placement` | Placement reads each scored run's file: its arrival maps, or its stored frames when the maps are absent or refused, the configuration it records, and its frames again for the all-clear units. It writes nothing to it, and the checks of the thresholds, the onsets and the real numbers it applies are the run file's own. |
| `quickEstimateReadsRunFiles` | dependency | `io_manager` | `quick_estimate` | A state's flow is read from the run file that kept it, and refused unless its rule stopped it (RunFile.read_flow_state, required_stop). |
| `batchReadsRunFiles` | dependency | `io_manager` | `release_batch` | The batch reads each run's /transport/ frames, TransportFrames as the run file writes them, after scripts/run_scenario.py has made the run. It does not import the run file's module. |
| `roomStatesReadRunFiles` | dependency | `io_manager` | `room_states` | A state's flow and its solve's checkpoint are read from the run file that holds them (RunFile). |
| `runnerReadsRunFiles` | dependency | `io_manager` | `run_scenario` | The runner reads the run file it summarises and its recovery record (RunFile, RecoveryRecord). |
| `siteDataReadsRunFiles` | dependency | `io_manager` | `site_data` | The velocity, the eddy viscosity and the plume are a run file's (RunFile). |
| `siteFiguresReadRunFiles` | dependency | `io_manager` | `site_figures` | The convergence figure is the record a run file keeps of its flow state (RunFile). |
| `framesReadRunFiles` | dependency | `io_manager` | `visual_frames` | The renderer's data side reads a run file's frames, maps, budgets and configuration (RunFile) and refuses maps of another counting (CUMULATIVE). It writes nothing to it. |
| `backendSharesMarchRecords` | dependency | `march_records` | `core_backend` | The backend steps the march's IntervalPlan, hands on_step a MarchStep, copies the budgets with copies_of and reads the recovery tracker through RecoveryTrackerView, the records both runs share so that neither imports the other. Types and constants. |
| `marchKeepsItsRecords` | dependency | `march_records` | `time_integration` | The march steps each interval by the march's records' IntervalPlan, hands on_step a MarchStep after each step's writes, copies the budgets with copies_of and reads the recovery challenge's 100:1 constants. The records are types and constants: no data flows. |
| `gridToBoundary` | interface | `mesh.gridOut` | `boundary_concentration.gridIn` | `GridContract` |
| `gridToVelocityBoundary` | interface | `mesh.gridOut` | `boundary_staggered.gridIn` | `GridContract` |
| `gridToVents` | interface | `mesh.gridOut` | `boundary_vents.gridIn` | `GridContract` |
| `gridToCoreBackend` | interface | `mesh.gridOut` | `core_backend.gridIn` | `GridContract` |
| `gridToForces` | interface | `mesh.gridOut` | `forces.gridIn` | `GridContract` |
| `gridToMomentum` | interface | `mesh.gridOut` | `momentum.gridIn` | `GridContract` |
| `gridToMonitor` | interface | `mesh.gridOut` | `monitor.gridIn` | `GridContract` |
| `gridToPageData` | interface | `mesh.gridOut` | `page_data.gridIn` | `GridContract` |
| `gridToPlacement` | interface | `mesh.gridOut` | `placement.gridIn` | `GridContract` |
| `gridToPressure` | interface | `mesh.gridOut` | `pressure.gridIn` | `GridContract` |
| `gridToQuickEstimate` | interface | `mesh.gridOut` | `quick_estimate.gridIn` | `GridContract` |
| `gridToBatch` | interface | `mesh.gridOut` | `release_batch.gridIn` | `GridContract` |
| `gridToRoomStates` | interface | `mesh.gridOut` | `room_states.gridIn` | `GridContract` |
| `gridToScheme` | interface | `mesh.gridOut` | `scalar_scheme.gridIn` | `GridContract` |
| `gridToScenarios` | interface | `mesh.gridOut` | `scenarios.gridIn` | `GridContract` |
| `gridToSiteData` | interface | `mesh.gridOut` | `site_data.gridIn` | `GridContract` |
| `gridToSiteFigures` | interface | `mesh.gridOut` | `site_figures.gridIn` | `GridContract` |
| `gridToFlowSolver` | interface | `mesh.gridOut` | `solver_staggered.gridIn` | `GridContract` |
| `gridToTransport` | interface | `mesh.gridOut` | `solver_transport.gridIn` | `GridContract` |
| `gridToStaggered` | interface | `mesh.gridOut` | `staggered.gridIn` | `GridContract` |
| `gridToMarch` | interface | `mesh.gridOut` | `time_integration.gridIn` | `GridContract` |
| `gridToTurbulence` | interface | `mesh.gridOut` | `turbulence.gridIn` | `GridContract` |
| `gridToFrames` | interface | `mesh.gridOut` | `visual_frames.gridIn` | `GridContract` |
| `pressureReadsThePrediction` | dependency | `momentum` | `pressure` | The pressure correction takes the momentum prediction of the same outer iteration (MomentumPrediction: the predicted faces and the un-relaxed diagonals, positive exactly at the unknown faces), which forms d = A / a_p. A hand-off inside the outer loop: no part outside the flow solve reads it. |
| `schemeBorrowsQuickFaceValues` | dependency | `momentum` | `scalar_scheme` | The scalar scheme computes the transport's unlimited QUICK face value with the momentum predictor's quick_face_values, so the flow and the particles use one quadratic. A function, no item. |
| `flowSolverPredictsMomentum` | dependency | `momentum` | `solver_staggered` | The outer loop builds the momentum predictor and calls it once per outer iteration, with the effective and the wall viscosity of the coupled solve and, for a time step, the time derivative. Inside the outer loop. |
| `backendFeedsTheMonitor` | dependency | `monitor` | `core_backend` | The backend hands the alert monitor the readings and channels the core's march returns (update_from_readings, update_from_chunk) and sets the arrival tracker from the core's state. The monitor still never writes a field. |
| `arrivalToRunFile` | interface | `monitor.arrivalOut` | `io_manager.arrivalIn` | `ArrivalRecordContract` |
| `marchRecordsHoldAlerts` | dependency | `monitor` | `march_records` | A MarchStep holds the alerts the step opened or closed, as the monitor's Alert records. A type, no item. |
| `placementReadsTheChannels` | dependency | `monitor` | `placement` | Placement reads the counter's channels by the monitor's rule (each class and every larger one, channel_sum and checked_channels) and which events carry contamination and when they start (contaminating_events), so that its maps and the monitor's read the same channels from the same onsets. Functions, no item. |
| `batchReadsSensorCells` | dependency | `monitor` | `release_batch` | The batch reads the configured sensors' cells (sensor_cells) to add them to the record's points. It reads no reading of the monitor: the record is read from the run's frames. |
| `runnerReadsAlerts` | dependency | `monitor` | `run_scenario` | The runner prints the alerts the run opened, as the monitor's Alert records. A type. |
| `monitorToMarch` | interface | `monitor.recordOut` | `time_integration.sensorIn` | `SensorRecordContract` |
| `framesReadTheChannels` | dependency | `monitor` | `visual_frames` | The renderer's data side reads the channels by the monitor's rule (channel_sum), the sensors' cells (sensor_cells) and the contaminating events (carries_contamination, contaminating_events), so what it draws is what the sensors read. Functions, no item. |
| `backendReadsMultigridConstants` | dependency | `multigrid` | `core_backend` | The backend reads the multigrid's four constants and hands them to the core's corrector. Constants, no item. |
| `pressurePreconditionedByMultigrid` | dependency | `multigrid` | `pressure` | The pressure correction builds the multigrid hierarchy from its five-point coefficients once per correction and preconditions each conjugate gradient iteration with one V-cycle; under the jacobi key it does not call it. Inside the outer loop. |
| `siteDataReadsThePagesRules` | dependency | `page_data` | `site_data` | The room's usable places follow the page's own configuration (load_page_spec). A function, no item. |
| `siteFiguresReadThePagesRules` | dependency | `page_data` | `site_figures` | The figures read the page's configuration through the converter's own reader (load_page_spec), so the website and the page leave out the same candidates. Functions, no item. |
| `propertiesToBoundary` | interface | `particles.propertiesOut` | `boundary_concentration.propertiesIn` | `ParticlePropertiesContract` |
| `backendBuildsParticlePhysics` | dependency | `particles` | `core_backend` | The backend builds ParticlePhysics from the configuration for the core's class step, as the march does. A type, no item. |
| `scenariosReadParticlePhysics` | dependency | `particles` | `scenarios` | The scenario manager is handed the particle physics, which it passes to each interval's concentration boundary. It reads none of the properties (prompt 118). |
| `propertiesToTransport` | interface | `particles.propertiesOut` | `solver_transport.propertiesIn` | `ParticlePropertiesContract` |
| `marchBuildsParticlePhysics` | dependency | `particles` | `time_integration` | The march builds the particle physics from the configuration and hands it to the concentration boundary and the transport solver. It reads nothing of it. |
| `pageDataReadsTheCandidates` | dependency | `placement` | `page_data` | The converter reads placement's candidate cells (candidates) to thin the record's points along each mounting surface. A function, no item. |
| `batchReadsTheCandidates` | dependency | `placement` | `release_batch` | The release batch takes placement's candidate cells (candidates) over the mountable set and the free air as the record's points, before the configured sensors are added. It reads no layout or score: the decision reference and the page answer from the record. |
| `framesReadTheLatency` | dependency | `placement` | `visual_frames` | The renderer's data side reads each layout's first alarm by placement's latency rule (latency). A function, no item. |
| `backendReadsPressureCorrector` | dependency | `pressure` | `core_backend` | The backend builds the core's corrector from a PressureCorrector's arguments, reads its two constants and returns a correction as PressureCorrection and a breakdown as the reference's error. |
| `siteFiguresScaleTheImbalance` | dependency | `pressure` | `site_figures` | The summed imbalance is shown over the through-flow the stopping rule scales it by (PressureCorrector.flux_scale). |
| `flowSolverCorrectsPressure` | dependency | `pressure` | `solver_staggered` | The outer loop builds the pressure corrector and calls it after each prediction, keeping its corrected faces and pressure, and reads its flux scale, its mass imbalance and its counts. Inside the outer loop. |
| `roomStatesRunTheEstimate` | dependency | `quick_estimate` | `room_states` | The states, their configurations, the settled flow and the estimate are the quick estimate's (load_states, state_mapping, settled_flow, march). Functions and types, no item. |
| `recordToPage` | interface | `release_batch.recordOut` | `decision_page.recordIn` | `ReleaseRecordContract` |
| `recordToReference` | interface | `release_batch.recordOut` | `decision_reference.recordIn` | `ReleaseRecordContract` |
| `recordToPageData` | interface | `release_batch.recordOut` | `page_data.recordIn` | `ReleaseRecordContract` |
| `quickEstimateReadsTheBatch` | dependency | `release_batch` | `quick_estimate` | The estimate releases at the batch's own spots, over its sources' footprints, for its hold and cap, and reads at its places (load_spec, BatchSetup, footprint), so its answers stand beside the records'. Functions and types, no item. |
| `batchRunnerRunsTheBatch` | dependency | `release_batch` | `release_batch_runner` | The runner loads the batch's specification, sets up its work folder, runs each spot and writes the batch file through the release batch's functions (load_spec, setup, run_batch, write_batch). |
| `roomStatesReleaseAsTheBatch` | dependency | `release_batch` | `room_states` | The spots, the places and the scenario a flow is solved under are the batch's (setup, spot_scenario), and so is the call of the scenario runner as a program (script_runner). Functions, no item. |
| `recordToSiteData` | interface | `release_batch.recordOut` | `site_data.recordIn` | `ReleaseRecordContract` |
| `recordToSiteFigures` | interface | `release_batch.recordOut` | `site_figures.recordIn` | `ReleaseRecordContract` |
| `schemeToTransport` | interface | `scalar_scheme.scheme` | `solver_transport.schemeClient` | `ScalarSchemeContract` |
| `schemeToTurbulence` | interface | `scalar_scheme.scheme` | `turbulence.schemeClient` | `ScalarSchemeContract` |
| `backendRunsTheScenario` | dependency | `scenarios` | `core_backend` | The backend's march reads the scenario manager's intervals (Interval) and the manager itself where the reference's march does. |
| `placementReadsFlowFingerprint` | dependency | `scenarios` | `placement` | Placement reads each interval's flow fingerprint (flow_fingerprint) to find the times an event's end changes the scenario's flow state, and marks a latency that falls after such a switch. A function, no item. |
| `quickEstimateReadsFlowFingerprint` | dependency | `scenarios` | `quick_estimate` | A flow is found in a run file by the state's own fingerprint (flow_fingerprint). A function, no item. |
| `batchReadsFlowFingerprint` | dependency | `scenarios` | `release_batch` | The batch records the flow state's fingerprint (flow_fingerprint) in the record's provenance. |
| `roomStatesReadFlowFingerprint` | dependency | `scenarios` | `room_states` | A flow is found in a run file by the state's own fingerprint (flow_fingerprint). A function, no item. |
| `planToMarch` | interface | `scenarios.planOut` | `time_integration.planIn` | `IntervalPlanContract` |
| `framesReadTheTimeline` | dependency | `scenarios` | `visual_frames` | The renderer's data side reads the scenario manager's intervals for the flow state in force at a time and where each event enters the room (ScenarioManager). |
| `siteDataReadsAsTheFigures` | dependency | `site_figures` | `site_data` | A room's records are read, and refused under another configuration, by the figures' own reader (room_records), so the website has one reading of a batch file. Functions, no item. |
| `flowToBoundary` | interface | `solver_staggered.flowOut` | `boundary_concentration.flowIn` | `FlowStateContract` |
| `backendSolvesTheFlow` | dependency | `solver_staggered` | `core_backend` | The backend's CoreSolver subclasses StaggeredSolver, replaces solve_steady with the core's outer iteration and keeps the reference's set-up, checkpoints, log lines and FlowState; it refuses solve_transient. |
| `flowToRunFile` | interface | `solver_staggered.flowOut` | `io_manager.flowIn` | `FlowStateContract` |
| `roomStatesReadTheCheckpoint` | dependency | `solver_staggered` | `room_states` | Whether a flow at its cap was still settling is read from the solve's own checkpoint and its residuals (SteadyCheckpoint). A type, no item. |
| `runnerReadsTransientFailures` | dependency | `solver_staggered` | `run_scenario` | The runner reports a tier-2 step at its cap (TransientStepError). A type. |
| `siteFiguresReadTheConvergence` | dependency | `solver_staggered` | `site_figures` | The convergence record is the flow solver's (ConvergenceRecord). A type. |
| `flowToMarch` | interface | `solver_staggered.flowOut` | `time_integration.flowIn` | `FlowStateContract` |
| `backendMapsTheBudget` | dependency | `solver_transport` | `core_backend` | The backend makes a MassBudget of a budget's ten terms by name, in DEPOSIT_SURFACES' order, and a ConservationBreachError of the core's breach. |
| `budgetToRunFile` | interface | `solver_transport.budgetOut` | `io_manager.budgetIn` | `BudgetContract` |
| `marchRecordsCopyBudgets` | dependency | `solver_transport` | `march_records` | A MarchStep holds copies of the transport solver's budgets after the step, MassBudget records copied by copies_of. A type, no item. |
| `runnerReadsConservationBreaches` | dependency | `solver_transport` | `run_scenario` | The runner reports a class's leftover at REQ-T05's limit (ConservationBreachError). A type. |
| `transportToMarch` | interface | `solver_transport.step` | `time_integration.stepClient` | `TransportStepContract` |
| `framesReadTheBudgets` | dependency | `solver_transport` | `visual_frames` | The renderer's data side reads the run file's last budgets as MassBudget records for each class's deposited share. A type. |
| `layoutToBoundary` | interface | `staggered.layoutOut` | `boundary_concentration.layoutIn` | `LayoutContract` |
| `layoutToVelocityBoundary` | interface | `staggered.layoutOut` | `boundary_staggered.layoutIn` | `LayoutContract` |
| `layoutToVents` | interface | `staggered.layoutOut` | `boundary_vents.layoutIn` | `LayoutContract` |
| `layoutToCoreBackend` | interface | `staggered.layoutOut` | `core_backend.layoutIn` | `LayoutContract` |
| `layoutToMomentum` | interface | `staggered.layoutOut` | `momentum.layoutIn` | `LayoutContract` |
| `layoutToPlacement` | interface | `staggered.layoutOut` | `placement.layoutIn` | `LayoutContract` |
| `layoutToPressure` | interface | `staggered.layoutOut` | `pressure.layoutIn` | `LayoutContract` |
| `layoutToFlowSolver` | interface | `staggered.layoutOut` | `solver_staggered.layoutIn` | `LayoutContract` |
| `layoutToTransport` | interface | `staggered.layoutOut` | `solver_transport.layoutIn` | `LayoutContract` |
| `layoutToMarch` | interface | `staggered.layoutOut` | `time_integration.layoutIn` | `LayoutContract` |
| `layoutToTurbulence` | interface | `staggered.layoutOut` | `turbulence.layoutIn` | `LayoutContract` |
| `backendReadsTheStoppingRule` | dependency | `stopping` | `core_backend` | The backend builds the core's StoppingRule2 from the rule's arguments, hands it RATE_WINDOW, which the core does not hold, and records the rule's version. |
| `flowSolverAsksTheStoppingRule` | dependency | `stopping` | `solver_staggered` | The outer loop builds the error_estimate rule and hands it each outer iteration's velocity step, the continuity readings and, with the turbulence model, the eddy viscosity's step and scale; the rule answers whether the solve has stopped. Its window, version and readings go into the state's convergence record, which the flow solver hands on. |
| `marchToRunFile` | interface | `time_integration.recordsOut` | `io_manager.recordsIn` | `TransportRecordsContract` |
| `fieldsToMonitor` | interface | `time_integration.fieldsOut` | `monitor.fieldsIn` | `ObservedFieldsContract` |
| `runnerRunsTheMarch` | dependency | `time_integration` | `run_scenario` | The runner calls the march's run and reads its records (run, RunRecord, TransientRunRecord, Provenance, FlowNotConvergedError): the run is the march's. |
| `backendReadsTheTurbulenceModel` | dependency | `turbulence` | `core_backend` | The backend builds the core's KEpsilon2 and TurbulenceBoundary2 from the reference's arguments and constants, returns their results as TurbulenceState and TurbulenceConditions and a positivity failure as PositivityError. |
| `turbulenceToFlowSolver` | interface | `turbulence.turbulenceOut` | `solver_staggered.turbulenceIn` | `TurbulenceStateContract` |
| `visualizeDrawsTheFrames` | dependency | `visual_frames` | `visualize` | The drawing side draws what the data side derives; it derives nothing itself. |

## Cascade: if you change a part, check what it hands to

Generated from the connections above, in place of the archived SYSTEM.md 3.2's hand-kept rows: for each part, the parts that receive an item from it, whichever end of the interface provides. What to check is each item's constraints and the obligations on the part that hands it over (the interface view and the requirements register).

| Changed part | Check these parts | Through |
|---|---|---|
| `boundary_concentration` | `core_backend`, `scenarios`, `solver_transport` | `(dependency)`, `ConcentrationFaces` |
| `boundary_registry` | `boundary_concentration`, `boundary_staggered`, `boundary_vents`, `core_backend`, `placement`, `quick_estimate`, `scenarios`, `turbulence` | `(dependency)`, `EdgeCoverage` |
| `boundary_staggered` | `core_backend`, `momentum`, `pressure`, `site_figures`, `solver_staggered`, `time_integration`, `turbulence` | `(dependency)`, `VelocityConditions` |
| `boundary_vents` | `boundary_concentration`, `boundary_staggered`, `quick_estimate`, `scenarios`, `turbulence` | `(dependency)`, `VelocityConditions` |
| `config` | `boundary_concentration`, `boundary_registry`, `boundary_staggered`, `boundary_vents`, `core_backend`, `forces`, `mesh`, `momentum`, `monitor`, `page_data`, `particles`, `placement`, `pressure`, `quick_estimate`, `release_batch`, `room_states`, `run_scenario`, `scenarios`, `site_data`, `site_figures`, `solver_staggered`, `solver_transport`, `staggered`, `time_integration`, `turbulence`, `visual_frames` | `Configuration` |
| `constants` | `particles` | `PhysicalConstants` |
| `core_backend` | `run_scenario`, `time_integration` | `(dependency)` |
| `cpu_core` | `core_backend` | `(dependency)` |
| `decision_reference` | `decision_page`, `page_data`, `site_data`, `site_figures` | `(dependency)` |
| `device_core` | `core_backend` | `(dependency)` |
| `device_lock` | `run_scenario` | `(dependency)` |
| `forces` | `time_integration` | `ObstacleForceSeries` |
| `io_manager` | `core_backend`, `placement`, `quick_estimate`, `release_batch`, `room_states`, `run_scenario`, `site_data`, `site_figures`, `time_integration`, `visual_frames` | `(dependency)`, `MarchCheckpoint` |
| `march_records` | `core_backend`, `time_integration` | `(dependency)` |
| `mesh` | `boundary_concentration`, `boundary_staggered`, `boundary_vents`, `core_backend`, `forces`, `momentum`, `monitor`, `page_data`, `placement`, `pressure`, `quick_estimate`, `release_batch`, `room_states`, `scalar_scheme`, `scenarios`, `site_data`, `site_figures`, `solver_staggered`, `solver_transport`, `staggered`, `time_integration`, `turbulence`, `visual_frames` | `Grid` |
| `momentum` | `pressure`, `scalar_scheme`, `solver_staggered` | `(dependency)` |
| `monitor` | `core_backend`, `io_manager`, `march_records`, `placement`, `release_batch`, `run_scenario`, `time_integration`, `visual_frames` | `(dependency)`, `AlertTable`, `ArrivalRecord`, `SensorReadings` |
| `multigrid` | `core_backend`, `pressure` | `(dependency)` |
| `page_data` | `site_data`, `site_figures` | `(dependency)` |
| `particles` | `boundary_concentration`, `core_backend`, `scenarios`, `solver_transport`, `time_integration` | `(dependency)`, `ParticleProperties` |
| `placement` | `page_data`, `release_batch`, `visual_frames` | `(dependency)` |
| `pressure` | `core_backend`, `site_figures`, `solver_staggered` | `(dependency)` |
| `quick_estimate` | `room_states` | `(dependency)` |
| `release_batch` | `decision_page`, `decision_reference`, `page_data`, `quick_estimate`, `release_batch_runner`, `room_states`, `site_data`, `site_figures` | `(dependency)`, `ReleaseRecord` |
| `scalar_scheme` | `solver_transport`, `turbulence` | `AdvectiveFlux`, `ImplicitResult` |
| `scenarios` | `core_backend`, `placement`, `quick_estimate`, `release_batch`, `room_states`, `time_integration`, `visual_frames` | `(dependency)`, `IntervalPlan` |
| `site_figures` | `site_data` | `(dependency)` |
| `solver_staggered` | `boundary_concentration`, `core_backend`, `io_manager`, `room_states`, `run_scenario`, `site_figures`, `time_integration` | `(dependency)`, `ConvergenceRecord`, `FlowState`, `WallFriction` |
| `solver_transport` | `core_backend`, `io_manager`, `march_records`, `run_scenario`, `scalar_scheme`, `time_integration`, `visual_frames` | `(dependency)`, `ClassField`, `MassBudget`, `SchemeInputs`, `StableStep` |
| `staggered` | `boundary_concentration`, `boundary_staggered`, `boundary_vents`, `core_backend`, `momentum`, `placement`, `pressure`, `solver_staggered`, `solver_transport`, `time_integration`, `turbulence` | `EdgeCellInputs`, `StaggeredLayout` |
| `stopping` | `core_backend`, `solver_staggered` | `(dependency)` |
| `time_integration` | `io_manager`, `monitor`, `run_scenario`, `solver_transport` | `(dependency)`, `AlertTable`, `ClassField`, `EddyViscosity`, `FaceDrift`, `FaceVelocities`, `MarchCheckpoint`, `SensorReadings`, `SourceRate`, `SweepCounts`, `TimeStep`, `TransportFrames` |
| `turbulence` | `core_backend`, `scalar_scheme`, `solver_staggered` | `(dependency)`, `ClassField`, `SchemeInputs`, `TurbulenceState` |
| `visual_frames` | `visualize` | `(dependency)` |

## The source's import graph beside the model

Derived from the import statements under `src/` by `scripts/gen_system_map.py`'s functions: the evidence the model is checked against (ADR-019 D.1). Each import between two modules that have parts, with what connects them in the model.

| Importer | Imported | Connected in the model by |
|---|---|---|
| `scripts/page_data.py` | `src/config.py` | `configToPageData` (interface) |
| `scripts/page_data.py` | `src/decision_reference.py` | `pageDataReadsTheReference` (dependency) |
| `scripts/page_data.py` | `src/mesh.py` | `gridToPageData` (interface) |
| `scripts/page_data.py` | `src/placement.py` | `pageDataReadsTheCandidates` (dependency) |
| `scripts/page_data.py` | `src/release_batch.py` | `recordToPageData` (interface) |
| `scripts/room_states.py` | `src/config.py` | `configToRoomStates` (interface) |
| `scripts/room_states.py` | `src/io_manager.py` | `roomStatesReadRunFiles` (dependency) |
| `scripts/room_states.py` | `src/mesh.py` | `gridToRoomStates` (interface) |
| `scripts/room_states.py` | `src/quick_estimate.py` | `roomStatesRunTheEstimate` (dependency) |
| `scripts/room_states.py` | `src/release_batch.py` | `roomStatesReleaseAsTheBatch` (dependency) |
| `scripts/room_states.py` | `src/scenarios.py` | `roomStatesReadFlowFingerprint` (dependency) |
| `scripts/room_states.py` | `src/solver_staggered.py` | `roomStatesReadTheCheckpoint` (dependency) |
| `scripts/run_release_batch.py` | `src/release_batch.py` | `batchRunnerRunsTheBatch` (dependency) |
| `scripts/run_scenario.py` | `src/config.py` | `configToRunner` (interface) |
| `scripts/run_scenario.py` | `src/core_backend.py` | `runnerRunsOnTheCore` (dependency) |
| `scripts/run_scenario.py` | `src/device_lock.py` | `runnerHoldsTheDevice` (dependency) |
| `scripts/run_scenario.py` | `src/io_manager.py` | `runnerReadsRunFiles` (dependency) |
| `scripts/run_scenario.py` | `src/monitor.py` | `runnerReadsAlerts` (dependency) |
| `scripts/run_scenario.py` | `src/solver_staggered.py` | `runnerReadsTransientFailures` (dependency) |
| `scripts/run_scenario.py` | `src/solver_transport.py` | `runnerReadsConservationBreaches` (dependency) |
| `scripts/run_scenario.py` | `src/time_integration.py` | `runnerRunsTheMarch` (dependency) |
| `scripts/site_data.py` | `scripts/page_data.py` | `siteDataReadsThePagesRules` (dependency) |
| `scripts/site_data.py` | `scripts/site_figures.py` | `siteDataReadsAsTheFigures` (dependency) |
| `scripts/site_data.py` | `src/config.py` | `configToSiteData` (interface) |
| `scripts/site_data.py` | `src/decision_reference.py` | `siteDataAsksTheReference` (dependency) |
| `scripts/site_data.py` | `src/io_manager.py` | `siteDataReadsRunFiles` (dependency) |
| `scripts/site_data.py` | `src/mesh.py` | `gridToSiteData` (interface) |
| `scripts/site_data.py` | `src/release_batch.py` | `recordToSiteData` (interface) |
| `scripts/site_figures.py` | `scripts/page_data.py` | `siteFiguresReadThePagesRules` (dependency) |
| `scripts/site_figures.py` | `src/boundary_staggered.py` | `siteFiguresBuildTheBoundary` (dependency) |
| `scripts/site_figures.py` | `src/config.py` | `configToSiteFigures` (interface) |
| `scripts/site_figures.py` | `src/decision_reference.py` | `siteFiguresAskTheReference` (dependency) |
| `scripts/site_figures.py` | `src/io_manager.py` | `siteFiguresReadRunFiles` (dependency) |
| `scripts/site_figures.py` | `src/mesh.py` | `gridToSiteFigures` (interface) |
| `scripts/site_figures.py` | `src/pressure.py` | `siteFiguresScaleTheImbalance` (dependency) |
| `scripts/site_figures.py` | `src/release_batch.py` | `recordToSiteFigures` (interface) |
| `scripts/site_figures.py` | `src/solver_staggered.py` | `siteFiguresReadTheConvergence` (dependency) |
| `scripts/visual_frames.py` | `src/config.py` | `configToFrames` (interface) |
| `scripts/visual_frames.py` | `src/io_manager.py` | `framesReadRunFiles` (dependency) |
| `scripts/visual_frames.py` | `src/mesh.py` | `gridToFrames` (interface) |
| `scripts/visual_frames.py` | `src/monitor.py` | `framesReadTheChannels` (dependency) |
| `scripts/visual_frames.py` | `src/placement.py` | `framesReadTheLatency` (dependency) |
| `scripts/visual_frames.py` | `src/scenarios.py` | `framesReadTheTimeline` (dependency) |
| `scripts/visual_frames.py` | `src/solver_transport.py` | `framesReadTheBudgets` (dependency) |
| `scripts/visualize.py` | `scripts/visual_frames.py` | `visualizeDrawsTheFrames` (dependency) |
| `src/boundary_concentration.py` | `src/boundary_registry.py` | `coverageToBoundary` (interface) |
| `src/boundary_concentration.py` | `src/boundary_vents.py` | `ventsToConcentrationBoundary` (interface) |
| `src/boundary_concentration.py` | `src/config.py` | `configToBoundary` (interface) |
| `src/boundary_concentration.py` | `src/mesh.py` | `gridToBoundary` (interface) |
| `src/boundary_concentration.py` | `src/particles.py` | `propertiesToBoundary` (interface) |
| `src/boundary_concentration.py` | `src/staggered.py` | `layoutToBoundary` (interface) |
| `src/boundary_registry.py` | `src/config.py` | `configToRegistry` (interface) |
| `src/boundary_staggered.py` | `src/boundary_registry.py` | `coverageToVelocityBoundary` (interface) |
| `src/boundary_staggered.py` | `src/boundary_vents.py` | `ventsToVelocityBoundary` (interface) |
| `src/boundary_staggered.py` | `src/config.py` | `configToVelocityBoundary` (interface) |
| `src/boundary_staggered.py` | `src/mesh.py` | `gridToVelocityBoundary` (interface) |
| `src/boundary_staggered.py` | `src/staggered.py` | `layoutToVelocityBoundary` (interface) |
| `src/boundary_vents.py` | `src/boundary_registry.py` | `coverageToVents` (interface) |
| `src/boundary_vents.py` | `src/config.py` | `configToVents` (interface) |
| `src/boundary_vents.py` | `src/mesh.py` | `gridToVents` (interface) |
| `src/boundary_vents.py` | `src/staggered.py` | `layoutToVents` (interface) |
| `src/core_backend.py` | `src/boundary_concentration.py` | `backendReadsConcentrationFaces` (dependency) |
| `src/core_backend.py` | `src/boundary_registry.py` | `coverageToCoreBackend` (interface) |
| `src/core_backend.py` | `src/boundary_staggered.py` | `backendReadsVelocityBoundary` (dependency) |
| `src/core_backend.py` | `src/config.py` | `configToCoreBackend` (interface) |
| `src/core_backend.py` | `src/io_manager.py` | `backendWritesRunFiles` (dependency) |
| `src/core_backend.py` | `src/march_records.py` | `backendSharesMarchRecords` (dependency) |
| `src/core_backend.py` | `src/mesh.py` | `gridToCoreBackend` (interface) |
| `src/core_backend.py` | `src/monitor.py` | `backendFeedsTheMonitor` (dependency) |
| `src/core_backend.py` | `src/multigrid.py` | `backendReadsMultigridConstants` (dependency) |
| `src/core_backend.py` | `src/particles.py` | `backendBuildsParticlePhysics` (dependency) |
| `src/core_backend.py` | `src/pressure.py` | `backendReadsPressureCorrector` (dependency) |
| `src/core_backend.py` | `src/scenarios.py` | `backendRunsTheScenario` (dependency) |
| `src/core_backend.py` | `src/solver_staggered.py` | `backendSolvesTheFlow` (dependency) |
| `src/core_backend.py` | `src/solver_transport.py` | `backendMapsTheBudget` (dependency) |
| `src/core_backend.py` | `src/staggered.py` | `layoutToCoreBackend` (interface) |
| `src/core_backend.py` | `src/stopping.py` | `backendReadsTheStoppingRule` (dependency) |
| `src/core_backend.py` | `src/turbulence.py` | `backendReadsTheTurbulenceModel` (dependency) |
| `src/forces.py` | `src/config.py` | `configToForces` (interface) |
| `src/forces.py` | `src/mesh.py` | `gridToForces` (interface) |
| `src/io_manager.py` | `src/solver_staggered.py` | `flowToRunFile` (interface) |
| `src/io_manager.py` | `src/solver_transport.py` | `budgetToRunFile` (interface) |
| `src/march_records.py` | `src/monitor.py` | `marchRecordsHoldAlerts` (dependency) |
| `src/march_records.py` | `src/solver_transport.py` | `marchRecordsCopyBudgets` (dependency) |
| `src/mesh.py` | `src/config.py` | `configToMesh` (interface) |
| `src/momentum.py` | `src/boundary_staggered.py` | `conditionsToMomentum` (interface) |
| `src/momentum.py` | `src/config.py` | `configToMomentum` (interface) |
| `src/momentum.py` | `src/mesh.py` | `gridToMomentum` (interface) |
| `src/momentum.py` | `src/staggered.py` | `layoutToMomentum` (interface) |
| `src/monitor.py` | `src/config.py` | `configToMonitor` (interface) |
| `src/monitor.py` | `src/io_manager.py` | `arrivalToRunFile` (interface) |
| `src/monitor.py` | `src/mesh.py` | `gridToMonitor` (interface) |
| `src/particles.py` | `src/config.py` | `configToParticles` (interface) |
| `src/particles.py` | `src/constants.py` | `constantsToParticles` (interface) |
| `src/placement.py` | `src/boundary_registry.py` | `coverageToPlacement` (interface) |
| `src/placement.py` | `src/config.py` | `configToPlacement` (interface) |
| `src/placement.py` | `src/io_manager.py` | `placementReadsRunFiles` (dependency) |
| `src/placement.py` | `src/mesh.py` | `gridToPlacement` (interface) |
| `src/placement.py` | `src/monitor.py` | `placementReadsTheChannels` (dependency) |
| `src/placement.py` | `src/scenarios.py` | `placementReadsFlowFingerprint` (dependency) |
| `src/placement.py` | `src/staggered.py` | `layoutToPlacement` (interface) |
| `src/pressure.py` | `src/boundary_staggered.py` | `conditionsToPressure` (interface) |
| `src/pressure.py` | `src/config.py` | `configToPressure` (interface) |
| `src/pressure.py` | `src/mesh.py` | `gridToPressure` (interface) |
| `src/pressure.py` | `src/momentum.py` | `pressureReadsThePrediction` (dependency) |
| `src/pressure.py` | `src/multigrid.py` | `pressurePreconditionedByMultigrid` (dependency) |
| `src/pressure.py` | `src/staggered.py` | `layoutToPressure` (interface) |
| `src/quick_estimate.py` | `src/boundary_registry.py` | `quickEstimateBuildsTheRegistry` (dependency) |
| `src/quick_estimate.py` | `src/boundary_vents.py` | `quickEstimateFindsTheFans` (dependency) |
| `src/quick_estimate.py` | `src/config.py` | `configToQuickEstimate` (interface) |
| `src/quick_estimate.py` | `src/io_manager.py` | `quickEstimateReadsRunFiles` (dependency) |
| `src/quick_estimate.py` | `src/mesh.py` | `gridToQuickEstimate` (interface) |
| `src/quick_estimate.py` | `src/release_batch.py` | `quickEstimateReadsTheBatch` (dependency) |
| `src/quick_estimate.py` | `src/scenarios.py` | `quickEstimateReadsFlowFingerprint` (dependency) |
| `src/release_batch.py` | `src/config.py` | `configToBatch` (interface) |
| `src/release_batch.py` | `src/decision_reference.py` | `recordToReference` (interface) |
| `src/release_batch.py` | `src/io_manager.py` | `batchReadsRunFiles` (dependency) |
| `src/release_batch.py` | `src/mesh.py` | `gridToBatch` (interface) |
| `src/release_batch.py` | `src/monitor.py` | `batchReadsSensorCells` (dependency) |
| `src/release_batch.py` | `src/placement.py` | `batchReadsTheCandidates` (dependency) |
| `src/release_batch.py` | `src/scenarios.py` | `batchReadsFlowFingerprint` (dependency) |
| `src/scalar_scheme.py` | `src/mesh.py` | `gridToScheme` (interface) |
| `src/scalar_scheme.py` | `src/momentum.py` | `schemeBorrowsQuickFaceValues` (dependency) |
| `src/scenarios.py` | `src/boundary_concentration.py` | `scenariosBuildConcentrationBoundary` (dependency) |
| `src/scenarios.py` | `src/boundary_registry.py` | `scenariosBuildTheRegistry` (dependency) |
| `src/scenarios.py` | `src/boundary_vents.py` | `scenariosCheckTheVents` (dependency) |
| `src/scenarios.py` | `src/config.py` | `configToScenarios` (interface) |
| `src/scenarios.py` | `src/mesh.py` | `gridToScenarios` (interface) |
| `src/scenarios.py` | `src/particles.py` | `scenariosReadParticlePhysics` (dependency) |
| `src/solver_staggered.py` | `src/boundary_staggered.py` | `conditionsToFlowSolver` (interface) |
| `src/solver_staggered.py` | `src/config.py` | `configToFlowSolver` (interface) |
| `src/solver_staggered.py` | `src/mesh.py` | `gridToFlowSolver` (interface) |
| `src/solver_staggered.py` | `src/momentum.py` | `flowSolverPredictsMomentum` (dependency) |
| `src/solver_staggered.py` | `src/pressure.py` | `flowSolverCorrectsPressure` (dependency) |
| `src/solver_staggered.py` | `src/staggered.py` | `layoutToFlowSolver` (interface) |
| `src/solver_staggered.py` | `src/stopping.py` | `flowSolverAsksTheStoppingRule` (dependency) |
| `src/solver_staggered.py` | `src/turbulence.py` | `turbulenceToFlowSolver` (interface) |
| `src/solver_transport.py` | `src/boundary_concentration.py` | `conditionsToTransport` (interface) |
| `src/solver_transport.py` | `src/config.py` | `configToTransport` (interface) |
| `src/solver_transport.py` | `src/mesh.py` | `gridToTransport` (interface) |
| `src/solver_transport.py` | `src/particles.py` | `propertiesToTransport` (interface) |
| `src/solver_transport.py` | `src/scalar_scheme.py` | `schemeToTransport` (interface) |
| `src/solver_transport.py` | `src/staggered.py` | `layoutToTransport` (interface) |
| `src/staggered.py` | `src/config.py` | `configToStaggered` (interface) |
| `src/staggered.py` | `src/mesh.py` | `gridToStaggered` (interface) |
| `src/time_integration.py` | `src/boundary_staggered.py` | `marchBuildsTheVelocityBoundary` (dependency) |
| `src/time_integration.py` | `src/config.py` | `configToMarch` (interface) |
| `src/time_integration.py` | `src/core_backend.py` | `marchRunsOnTheCore` (dependency) |
| `src/time_integration.py` | `src/forces.py` | `forcesToMarch` (interface) |
| `src/time_integration.py` | `src/io_manager.py` | `marchToRunFile` (interface) |
| `src/time_integration.py` | `src/march_records.py` | `marchKeepsItsRecords` (dependency) |
| `src/time_integration.py` | `src/mesh.py` | `gridToMarch` (interface) |
| `src/time_integration.py` | `src/monitor.py` | `fieldsToMonitor` (interface) |
| `src/time_integration.py` | `src/particles.py` | `marchBuildsParticlePhysics` (dependency) |
| `src/time_integration.py` | `src/scenarios.py` | `planToMarch` (interface) |
| `src/time_integration.py` | `src/solver_staggered.py` | `flowToMarch` (interface) |
| `src/time_integration.py` | `src/solver_transport.py` | `transportToMarch` (interface) |
| `src/time_integration.py` | `src/staggered.py` | `layoutToMarch` (interface) |
| `src/turbulence.py` | `src/boundary_registry.py` | `coverageToTurbulence` (interface) |
| `src/turbulence.py` | `src/boundary_staggered.py` | `conditionsToTurbulence` (interface) |
| `src/turbulence.py` | `src/boundary_vents.py` | `ventsToTurbulence` (interface) |
| `src/turbulence.py` | `src/config.py` | `configToTurbulence` (interface) |
| `src/turbulence.py` | `src/mesh.py` | `gridToTurbulence` (interface) |
| `src/turbulence.py` | `src/scalar_scheme.py` | `schemeToTurbulence` (interface) |
| `src/turbulence.py` | `src/staggered.py` | `layoutToTurbulence` (interface) |

## Imports that cross the edge of the model

A modelled part's module on one side, a module with no part yet on the other. Not a failure: the other module's slice has not landed (ADR-019 G).

| Importer | Imported |
|---|---|

## Modules pending migration

