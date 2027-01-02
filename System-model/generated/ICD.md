<!-- GENERATED from System-model/*.sysml (model hash a540df1ba47fa766). Do not edit by hand. -->
# Interface view

- Model: `System-model/` (00_types.sysml, 01_context.sysml, 02_interfaces.sysml, 03_architecture.sysml, 03_logical.sysml, 04_behavior.sysml, 05_requirements.sysml, 06_verification.sysml, 07_views.sysml)
- Model hash: `a540df1ba47fa766`
- Regenerate: `scripts/sysml.ps1 all` (Windows) or `bash scripts/sysml_wsl.sh all` (WSL2)

## Parts and ports

| Part | Module | Role | Port | Port definition | Carries |
|---|---|---|---|---|---|
| `boundary_concentration` | `src/boundary_concentration.py` | modelled | `conditionsOut` | `ConcentrationConditionsPort` | out `ConcentrationFaces[1..*]`, read-only |
| `boundary_concentration` | `src/boundary_concentration.py` | modelled | `configIn` | `~ConfigurationPort` | in `Configuration`, read-only |
| `boundary_concentration` | `src/boundary_concentration.py` | modelled | `coverageIn` | `~CoveragePort` | in `EdgeCoverage[0..*]`, read-only |
| `boundary_concentration` | `src/boundary_concentration.py` | modelled | `flowIn` | `~FlowStatePort` | in `FlowState`, read-only; in `ConvergenceRecord[0..1]`, read-only; in `WallFriction`, read-only |
| `boundary_concentration` | `src/boundary_concentration.py` | modelled | `gridIn` | `~GridPort` | in `Grid`, read-only |
| `boundary_concentration` | `src/boundary_concentration.py` | modelled | `layoutIn` | `~LayoutPort` | in `StaggeredLayout`, read-only; in `EdgeCellInputs[0..*]`, read-only |
| `boundary_concentration` | `src/boundary_concentration.py` | modelled | `propertiesIn` | `~ParticlePropertiesPort` | in `ParticleProperties`, read-only |
| `boundary_concentration` | `src/boundary_concentration.py` | modelled | `ventsIn` | `~VelocityConditionsPort` | in `VelocityConditions`, read-only |
| `boundary_registry` | `src/boundary_registry.py` | modelled | `configIn` | `~ConfigurationPort` | in `Configuration`, read-only |
| `boundary_registry` | `src/boundary_registry.py` | modelled | `coverageOut` | `CoveragePort` | out `EdgeCoverage[0..*]`, read-only |
| `boundary_staggered` | `src/boundary_staggered.py` | modelled | `conditionsOut` | `VelocityConditionsPort` | out `VelocityConditions`, read-only |
| `boundary_staggered` | `src/boundary_staggered.py` | modelled | `configIn` | `~ConfigurationPort` | in `Configuration`, read-only |
| `boundary_staggered` | `src/boundary_staggered.py` | modelled | `coverageIn` | `~CoveragePort` | in `EdgeCoverage[0..*]`, read-only |
| `boundary_staggered` | `src/boundary_staggered.py` | modelled | `gridIn` | `~GridPort` | in `Grid`, read-only |
| `boundary_staggered` | `src/boundary_staggered.py` | modelled | `layoutIn` | `~LayoutPort` | in `StaggeredLayout`, read-only; in `EdgeCellInputs[0..*]`, read-only |
| `boundary_staggered` | `src/boundary_staggered.py` | modelled | `ventsIn` | `~VelocityConditionsPort` | in `VelocityConditions`, read-only |
| `boundary_vents` | `src/boundary_vents.py` | modelled | `conditionsOut` | `VelocityConditionsPort` | out `VelocityConditions`, read-only |
| `boundary_vents` | `src/boundary_vents.py` | modelled | `configIn` | `~ConfigurationPort` | in `Configuration`, read-only |
| `boundary_vents` | `src/boundary_vents.py` | modelled | `coverageIn` | `~CoveragePort` | in `EdgeCoverage[0..*]`, read-only |
| `boundary_vents` | `src/boundary_vents.py` | modelled | `gridIn` | `~GridPort` | in `Grid`, read-only |
| `boundary_vents` | `src/boundary_vents.py` | modelled | `layoutIn` | `~LayoutPort` | in `StaggeredLayout`, read-only; in `EdgeCellInputs[0..*]`, read-only |
| `config` | `src/config.py` | modelled | `configOut` | `ConfigurationPort` | out `Configuration`, read-only |
| `constants` | `src/constants.py` | modelled | `constantsOut` | `ConstantsPort` | out `PhysicalConstants`, read-only |
| `core_backend` | `src/core_backend.py` | modelled | `configIn` | `~ConfigurationPort` | in `Configuration`, read-only |
| `core_backend` | `src/core_backend.py` | modelled | `coverageIn` | `~CoveragePort` | in `EdgeCoverage[0..*]`, read-only |
| `core_backend` | `src/core_backend.py` | modelled | `gridIn` | `~GridPort` | in `Grid`, read-only |
| `core_backend` | `src/core_backend.py` | modelled | `layoutIn` | `~LayoutPort` | in `StaggeredLayout`, read-only; in `EdgeCellInputs[0..*]`, read-only |
| `cpu_core` | `core/` | modelled | - | - | - |
| `decision_page` | `site/decision_tools/decision.js` | modelled | `recordIn` | `~ReleaseRecordPort` | in `ReleaseRecord`, read-only |
| `decision_reference` | `src/decision_reference.py` | modelled | `recordIn` | `~ReleaseRecordPort` | in `ReleaseRecord`, read-only |
| `device_core` | `core/cuda/` | modelled | - | - | - |
| `device_lock` | `src/device_lock.py` | modelled | `claimOut` | `DeviceClaimPort` | out `DeviceClaim` |
| `forces` | `src/forces.py` | modelled | `configIn` | `~ConfigurationPort` | in `Configuration`, read-only |
| `forces` | `src/forces.py` | modelled | `forcesOut` | `ObstacleForcePort` | out `ObstacleForceSeries` |
| `forces` | `src/forces.py` | modelled | `gridIn` | `~GridPort` | in `Grid`, read-only |
| `io_manager` | `src/io_manager.py` | modelled | `arrivalIn` | `~ArrivalRecordPort` | in `ArrivalRecord` |
| `io_manager` | `src/io_manager.py` | modelled | `budgetIn` | `~BudgetPort` | in `MassBudget`, read-only |
| `io_manager` | `src/io_manager.py` | modelled | `flowIn` | `~FlowStatePort` | in `FlowState`, read-only; in `ConvergenceRecord[0..1]`, read-only; in `WallFriction`, read-only |
| `io_manager` | `src/io_manager.py` | modelled | `recordsIn` | `~TransportRecordsPort` | in `TransportFrames`; in `SensorReadings[0..1]`; in `SweepCounts`; in `AlertTable[0..1]`; in `MarchCheckpoint`; out `MarchCheckpoint[0..1]` |
| `march_records` | `src/march_records.py` | modelled | - | - | - |
| `mesh` | `src/mesh.py` | modelled | `configIn` | `~ConfigurationPort` | in `Configuration`, read-only |
| `mesh` | `src/mesh.py` | modelled | `gridOut` | `GridPort` | out `Grid`, read-only |
| `momentum` | `src/momentum.py` | modelled | `conditionsIn` | `~VelocityConditionsPort` | in `VelocityConditions`, read-only |
| `momentum` | `src/momentum.py` | modelled | `configIn` | `~ConfigurationPort` | in `Configuration`, read-only |
| `momentum` | `src/momentum.py` | modelled | `gridIn` | `~GridPort` | in `Grid`, read-only |
| `momentum` | `src/momentum.py` | modelled | `layoutIn` | `~LayoutPort` | in `StaggeredLayout`, read-only; in `EdgeCellInputs[0..*]`, read-only |
| `monitor` | `src/monitor.py` | modelled | `arrivalOut` | `ArrivalRecordPort` | out `ArrivalRecord` |
| `monitor` | `src/monitor.py` | modelled | `configIn` | `~ConfigurationPort` | in `Configuration`, read-only |
| `monitor` | `src/monitor.py` | modelled | `fieldsIn` | `~ObservedFieldsPort` | in `ClassField[1..*]`, read-only |
| `monitor` | `src/monitor.py` | modelled | `gridIn` | `~GridPort` | in `Grid`, read-only |
| `monitor` | `src/monitor.py` | modelled | `recordOut` | `SensorRecordPort` | out `SensorReadings`; out `AlertTable` |
| `multigrid` | `src/multigrid.py` | modelled | - | - | - |
| `page_data` | `scripts/page_data.py` | modelled | `configIn` | `~ConfigurationPort` | in `Configuration`, read-only |
| `page_data` | `scripts/page_data.py` | modelled | `gridIn` | `~GridPort` | in `Grid`, read-only |
| `page_data` | `scripts/page_data.py` | modelled | `recordIn` | `~ReleaseRecordPort` | in `ReleaseRecord`, read-only |
| `particles` | `src/particles.py` | modelled | `configIn` | `~ConfigurationPort` | in `Configuration`, read-only |
| `particles` | `src/particles.py` | modelled | `constantsIn` | `~ConstantsPort` | in `PhysicalConstants`, read-only |
| `particles` | `src/particles.py` | modelled | `propertiesOut` | `ParticlePropertiesPort` | out `ParticleProperties`, read-only |
| `placement` | `src/placement.py` | modelled | `configIn` | `~ConfigurationPort` | in `Configuration`, read-only |
| `placement` | `src/placement.py` | modelled | `coverageIn` | `~CoveragePort` | in `EdgeCoverage[0..*]`, read-only |
| `placement` | `src/placement.py` | modelled | `gridIn` | `~GridPort` | in `Grid`, read-only |
| `placement` | `src/placement.py` | modelled | `layoutIn` | `~LayoutPort` | in `StaggeredLayout`, read-only; in `EdgeCellInputs[0..*]`, read-only |
| `placement` | `src/placement.py` | modelled | `placementOut` | `SensorPlacementPort` | out `SensorLayout[0..*]`; out `LayoutScore[0..*]`; out `ClearScore[0..*]` |
| `pressure` | `src/pressure.py` | modelled | `conditionsIn` | `~VelocityConditionsPort` | in `VelocityConditions`, read-only |
| `pressure` | `src/pressure.py` | modelled | `configIn` | `~ConfigurationPort` | in `Configuration`, read-only |
| `pressure` | `src/pressure.py` | modelled | `gridIn` | `~GridPort` | in `Grid`, read-only |
| `pressure` | `src/pressure.py` | modelled | `layoutIn` | `~LayoutPort` | in `StaggeredLayout`, read-only; in `EdgeCellInputs[0..*]`, read-only |
| `quick_estimate` | `src/quick_estimate.py` | modelled | `configIn` | `~ConfigurationPort` | in `Configuration`, read-only |
| `quick_estimate` | `src/quick_estimate.py` | modelled | `gridIn` | `~GridPort` | in `Grid`, read-only |
| `release_batch` | `src/release_batch.py` | modelled | `configIn` | `~ConfigurationPort` | in `Configuration`, read-only |
| `release_batch` | `src/release_batch.py` | modelled | `gridIn` | `~GridPort` | in `Grid`, read-only |
| `release_batch` | `src/release_batch.py` | modelled | `recordOut` | `ReleaseRecordPort` | out `ReleaseRecord`, read-only |
| `release_batch_runner` | `scripts/run_release_batch.py` | modelled | - | - | - |
| `room_states` | `scripts/room_states.py` | modelled | `configIn` | `~ConfigurationPort` | in `Configuration`, read-only |
| `room_states` | `scripts/room_states.py` | modelled | `gridIn` | `~GridPort` | in `Grid`, read-only |
| `run_scenario` | `scripts/run_scenario.py` | modelled | `configIn` | `~ConfigurationPort` | in `Configuration`, read-only |
| `scalar_scheme` | `src/scalar_scheme.py` | modelled | `gridIn` | `~GridPort` | in `Grid`, read-only |
| `scalar_scheme` | `src/scalar_scheme.py` | modelled | `scheme` | `ScalarSchemePort` | in `ClassField`, read-only; in `SchemeInputs`, read-only; out `AdvectiveFlux`; out `ImplicitResult` |
| `scenarios` | `src/scenarios.py` | modelled | `configIn` | `~ConfigurationPort` | in `Configuration`, read-only |
| `scenarios` | `src/scenarios.py` | modelled | `gridIn` | `~GridPort` | in `Grid`, read-only |
| `scenarios` | `src/scenarios.py` | modelled | `planOut` | `IntervalPlanPort` | out `IntervalPlan[1..*]`, read-only |
| `site_data` | `scripts/site_data.py` | modelled | `configIn` | `~ConfigurationPort` | in `Configuration`, read-only |
| `site_data` | `scripts/site_data.py` | modelled | `gridIn` | `~GridPort` | in `Grid`, read-only |
| `site_data` | `scripts/site_data.py` | modelled | `recordIn` | `~ReleaseRecordPort` | in `ReleaseRecord`, read-only |
| `site_figures` | `scripts/site_figures.py` | modelled | `configIn` | `~ConfigurationPort` | in `Configuration`, read-only |
| `site_figures` | `scripts/site_figures.py` | modelled | `gridIn` | `~GridPort` | in `Grid`, read-only |
| `site_figures` | `scripts/site_figures.py` | modelled | `recordIn` | `~ReleaseRecordPort` | in `ReleaseRecord`, read-only |
| `solver_staggered` | `src/solver_staggered.py` | modelled | `conditionsIn` | `~VelocityConditionsPort` | in `VelocityConditions`, read-only |
| `solver_staggered` | `src/solver_staggered.py` | modelled | `configIn` | `~ConfigurationPort` | in `Configuration`, read-only |
| `solver_staggered` | `src/solver_staggered.py` | modelled | `flowOut` | `FlowStatePort` | out `FlowState`, read-only; out `ConvergenceRecord[0..1]`, read-only; out `WallFriction`, read-only |
| `solver_staggered` | `src/solver_staggered.py` | modelled | `gridIn` | `~GridPort` | in `Grid`, read-only |
| `solver_staggered` | `src/solver_staggered.py` | modelled | `layoutIn` | `~LayoutPort` | in `StaggeredLayout`, read-only; in `EdgeCellInputs[0..*]`, read-only |
| `solver_staggered` | `src/solver_staggered.py` | modelled | `turbulenceIn` | `~TurbulenceStatePort` | in `TurbulenceState`, read-only |
| `solver_transport` | `src/solver_transport.py` | modelled | `budgetOut` | `BudgetPort` | out `MassBudget`, read-only |
| `solver_transport` | `src/solver_transport.py` | modelled | `conditionsIn` | `~ConcentrationConditionsPort` | in `ConcentrationFaces[1..*]`, read-only |
| `solver_transport` | `src/solver_transport.py` | modelled | `configIn` | `~ConfigurationPort` | in `Configuration`, read-only |
| `solver_transport` | `src/solver_transport.py` | modelled | `gridIn` | `~GridPort` | in `Grid`, read-only |
| `solver_transport` | `src/solver_transport.py` | modelled | `layoutIn` | `~LayoutPort` | in `StaggeredLayout`, read-only; in `EdgeCellInputs[0..*]`, read-only |
| `solver_transport` | `src/solver_transport.py` | modelled | `propertiesIn` | `~ParticlePropertiesPort` | in `ParticleProperties`, read-only |
| `solver_transport` | `src/solver_transport.py` | modelled | `schemeClient` | `~ScalarSchemePort` | out `ClassField`, read-only; out `SchemeInputs`, read-only; in `AdvectiveFlux`; in `ImplicitResult` |
| `solver_transport` | `src/solver_transport.py` | modelled | `step` | `TransportStepPort` | in `FaceVelocities`, read-only; in `ClassField`, read-only; in `TimeStep`; in `SourceRate[0..1]`, read-only; in `EddyViscosity[0..1]`, read-only; in `FaceDrift[0..1]`, read-only; out `ClassField`; out `MassBudget`; out `StableStep` |
| `staggered` | `src/staggered.py` | modelled | `configIn` | `~ConfigurationPort` | in `Configuration`, read-only |
| `staggered` | `src/staggered.py` | modelled | `gridIn` | `~GridPort` | in `Grid`, read-only |
| `staggered` | `src/staggered.py` | modelled | `layoutOut` | `LayoutPort` | out `StaggeredLayout`, read-only; out `EdgeCellInputs[0..*]`, read-only |
| `stopping` | `src/stopping.py` | modelled | - | - | - |
| `time_integration` | `src/time_integration.py` | modelled | `configIn` | `~ConfigurationPort` | in `Configuration`, read-only |
| `time_integration` | `src/time_integration.py` | modelled | `fieldsOut` | `ObservedFieldsPort` | out `ClassField[1..*]`, read-only |
| `time_integration` | `src/time_integration.py` | modelled | `flowIn` | `~FlowStatePort` | in `FlowState`, read-only; in `ConvergenceRecord[0..1]`, read-only; in `WallFriction`, read-only |
| `time_integration` | `src/time_integration.py` | modelled | `forcesIn` | `~ObstacleForcePort` | in `ObstacleForceSeries` |
| `time_integration` | `src/time_integration.py` | modelled | `gridIn` | `~GridPort` | in `Grid`, read-only |
| `time_integration` | `src/time_integration.py` | modelled | `layoutIn` | `~LayoutPort` | in `StaggeredLayout`, read-only; in `EdgeCellInputs[0..*]`, read-only |
| `time_integration` | `src/time_integration.py` | modelled | `planIn` | `~IntervalPlanPort` | in `IntervalPlan[1..*]`, read-only |
| `time_integration` | `src/time_integration.py` | modelled | `recordsOut` | `TransportRecordsPort` | out `TransportFrames`; out `SensorReadings[0..1]`; out `SweepCounts`; out `AlertTable[0..1]`; out `MarchCheckpoint`; in `MarchCheckpoint[0..1]` |
| `time_integration` | `src/time_integration.py` | modelled | `sensorIn` | `~SensorRecordPort` | in `SensorReadings`; in `AlertTable` |
| `time_integration` | `src/time_integration.py` | modelled | `stepClient` | `~TransportStepPort` | out `FaceVelocities`, read-only; out `ClassField`, read-only; out `TimeStep`; out `SourceRate[0..1]`, read-only; out `EddyViscosity[0..1]`, read-only; out `FaceDrift[0..1]`, read-only; in `ClassField`; in `MassBudget`; in `StableStep` |
| `turbulence` | `src/turbulence.py` | modelled | `conditionsIn` | `~VelocityConditionsPort` | in `VelocityConditions`, read-only |
| `turbulence` | `src/turbulence.py` | modelled | `configIn` | `~ConfigurationPort` | in `Configuration`, read-only |
| `turbulence` | `src/turbulence.py` | modelled | `coverageIn` | `~CoveragePort` | in `EdgeCoverage[0..*]`, read-only |
| `turbulence` | `src/turbulence.py` | modelled | `gridIn` | `~GridPort` | in `Grid`, read-only |
| `turbulence` | `src/turbulence.py` | modelled | `layoutIn` | `~LayoutPort` | in `StaggeredLayout`, read-only; in `EdgeCellInputs[0..*]`, read-only |
| `turbulence` | `src/turbulence.py` | modelled | `schemeClient` | `~ScalarSchemePort` | out `ClassField`, read-only; out `SchemeInputs`, read-only; in `AdvectiveFlux`; in `ImplicitResult` |
| `turbulence` | `src/turbulence.py` | modelled | `turbulenceOut` | `TurbulenceStatePort` | out `TurbulenceState`, read-only |
| `turbulence` | `src/turbulence.py` | modelled | `ventsIn` | `~VelocityConditionsPort` | in `VelocityConditions`, read-only |
| `visual_frames` | `scripts/visual_frames.py` | modelled | `configIn` | `~ConfigurationPort` | in `Configuration`, read-only |
| `visual_frames` | `scripts/visual_frames.py` | modelled | `gridIn` | `~GridPort` | in `Grid`, read-only |
| `visualize` | `scripts/visualize.py` | modelled | - | - | - |

## Items

An item is a data contract, not a signature: what a consumer relies on. Shapes are in terms of the grid; `read-only` is stated where the item flows, in the table above.

| Item | Specializes | Shape | dtype | Layout | Unit | Members | Constraints |
|---|---|---|---|---|---|---|---|
| `AdvectiveFlux` | - | - | - | - | - | `u: UFaceParticleRate`<br>`v: VFaceParticleRate` | **boundedFaceValue**: The face concentration lies between the values of the two cells the face separates, and equals the upstream cell's where the downstream difference is zero, so a uniform field takes its own value on every face.<br>**boundaryFaceValue**: At a domain face the value is the inflow concentration where the flux enters and the adjacent cell's where it leaves; a far node in a SOLID cell reads as the upstream value. |
| `AlertTable` | - | - | - | - | - | `alerts: Natural` | - |
| `ArrivalMaps` | FieldArray | [events, channels, grid.ny, grid.nx] | float64 | rowMajorContiguous | s | `events: Natural`<br>`channels: Natural` | - |
| `ArrivalRecord` | - | - | - | - | - | `first_above: ArrivalMaps` | - |
| `BudgetRows` | FieldArray | [frames, classes, terms] | float64 | rowMajorContiguous | m^-1 | `frames: Natural`<br>`classes: Natural`<br>`terms: Natural` = 10 | - |
| `CappedSeries` | FieldArray | [steps, classes] | bool8 | rowMajorContiguous | one | `steps: Natural`<br>`classes: Natural` | - |
| `CellClassification` | FieldArray | [grid.ny, grid.nx] | int32 | rowMajorContiguous | one | - | - |
| `CellField` | FieldArray | [grid.ny, grid.nx] | float64 | rowMajorContiguous | - | - | - |
| `CellPressure` | CellField | [grid.ny, grid.nx] | float64 | rowMajorContiguous | Pa | - | - |
| `CellVolumeRate` | CellField | [grid.ny, grid.nx] | float64 | rowMajorContiguous | m^2/s | - | - |
| `ClassField` | CellField | [grid.ny, grid.nx] | float64 | rowMajorContiguous | m^-3 | - | **nonNegative**: No value is below zero, at any cell and any step (REQ-T12).<br>**finite**: Every value is finite.<br>**zeroInSolid**: A SOLID cell holds zero after every step. |
| `ClearScore` | - | - | - | - | - | `layoutClear: DurationValue[0..*]`<br>`roomClear: DurationValue[0..*]`<br>`roomCells: Natural[0..*]`<br>`premature: DurationValue[0..*]`<br>`spacing: DurationValue[0..*]` | **frameResolved**: Every clear time is read from the stored frames at or after the end of the scenario's last event, and is late by up to the frame spacing. |
| `ConcentrationFaces` | - | - | - | - | - | `inflow_u: UFaceConcentration`<br>`inflow_v: VFaceConcentration`<br>`deposition_u: UFaceSpeed`<br>`deposition_v: VFaceSpeed`<br>`surface_u: UFaceCode`<br>`surface_v: VFaceCode`<br>`settling_v: VFaceMask`<br>`vent_u: UFaceMask[0..1]`<br>`vent_v: VFaceMask[0..1]`<br>`recirculation: Recirculation[0..*]` | **readOnly**: Every array is read-only.<br>**inflowNonNegative**: An inflow value is the concentration an inward flux carries: finite, non-negative, and zero except at an inlet or a discharge vent with a configured concentration.<br>**depositionNonNegative**: A deposition velocity is finite and non-negative: the class's value for the face's surface at every wall face, domain and SOLID-adjacent, and zero elsewhere and on a surface named none.<br>**surfaceCodes**: A surface code is 0 (none), 1 (floor), 2 (ceiling) or 3 (wall): the surface a depositing face is booked to in the budget.<br>**settlingBetweenAirCells**: settling_v is true exactly on the horizontal faces between two cells that are not SOLID, so never on the domain's top or bottom faces. There is no settling_u: settling acts in -y.<br>**ventsDoNotDeposit**: A vent face bounds a SOLID cell and carries a flux; its surface code is 0. Absent vent masks mean no vent. |
| `Configuration` | - | - | - | - | - | `room: RoomSettings`<br>`fluidAndParticles: FluidAndParticleSettings`<br>`flowSolve: FlowSolveSettings`<br>`transport: TransportSettings[0..1]`<br>`turbulence: TurbulenceSettings[0..1]`<br>`scenario: ScenarioSettings[0..1]`<br>`monitoring: MonitoringSettings`<br>`placement: PlacementSettings[0..1]`<br>`runControl: RunControlSettings` | **everyParameterFromIt**: Every simulation parameter a part reads comes from the configuration, and no part defines its own (REQ-C01). The names a key may take and the bounds on its values are the configuration module's constants, which the parts import.<br>**validatedAtLoad**: Every key is validated when it is loaded, each refusal naming the key (REQ-C02): a missing key, a wrong type, a bool or a value that is not finite where a number is expected, a value out of range, and a key that its section or entry does not take: an unknown section of the file, and an unknown key of the domain, fluid, particle, HEPA reference, solver, transport, turbulence, transient and placement blocks, of a segment, an obstacle, a sensor or a mesh axis, and of the scenario and its events (every fixed-form section since prompt 117). The thresholds by size are keyed by diameter text, and a key that is no diameter is kept and passed over where the limits are read.<br>**scenarioIsItsBaseWithItsChanges**: A scenario's values are its base's with its own changes: its own sections merged over the base's, mappings merging and lists replacing whole, and each interval's configuration the merged base with the boundary changes of the events active in it (REQ-C03).<br>**siUnits**: Every value is in SI units: metres, seconds, kilograms, pascals, kelvin.<br>**recordsWhatItLoaded**: The configuration keeps the mapping it loaded, the file as read or a scenario's merged base followed by its scenario section, and a copy of it is what a run records and a restart is checked against. |
| `ConvergenceRecord` | - | - | - | - | - | `residuals: ResidualSeries`<br>`velocitySteps: VelocityStepSeries`<br>`viscositySteps: ViscosityStepSeries`<br>`stoppingRule: String`<br>`ruleVersion: Natural[0..1]`<br>`readings: Real[0..*]` | **oneResidualPerOuterIteration**: The residual series holds exactly the state's outer count of entries.<br>**readBackBitwise**: Every series is stored as little-endian float64 and read back bit for bit.<br>**notRecordedIsNotEmpty**: A state written before the record existed reads as convergence not recorded, never as an empty series. |
| `DeviceClaim` | - | - | - | - | - | `holder: String`<br>`since: String`<br>`waited: DurationValue` | **oneRunAtATime**: The claim is the operating system's exclusive lock on one file under the user's home, or the file a variable names for a test; a second run waits for it and says so.<br>**releasedWithItsProcess**: It ends with the last process holding the file open, however that process ends; nothing serves it and nothing listens.<br>**handedToTheChild**: A child the holder starts holds it through the inherited open file and takes no other; a handed descriptor that is not the lock's file, or is that file where another process holds the lock, is refused. |
| `DissipationRate` | CellField | [grid.ny, grid.nx] | float64 | rowMajorContiguous | m^2/s^3 | - | - |
| `EddyViscosity` | CellField | [grid.ny, grid.nx] | float64 | rowMajorContiguous | m^2/s | - | **nonNegativeInAir**: Non-negative and finite in every cell that is not SOLID; a SOLID cell's value is not read. |
| `EdgeCellInputs` | - | - | - | - | - | `coordinates: EdgeCoordinates`<br>`solid: EdgeSolidMask` | **inFaceOrder**: Entry k sits behind the k-th face of its edge: row 0 for the bottom edge, row ny - 1 for the top, column 0 for the left and column nx - 1 for the right.<br>**readOnly**: The arrays are read, never written, by the layers that take them. |
| `EdgeCoordinates` | FieldArray | [faces] | float64 | rowMajorContiguous | m | `faces: Natural` | - |
| `EdgeCoverage` | - | - | - | - | - | `segment: String[0..1]`<br>`conditionType: String`<br>`uPrescribed: SpeedValue`<br>`vPrescribed: SpeedValue`<br>`solid: Boolean` | **firstCoveringSegment**: A segment covers a point when it sits on the same edge and the point's coordinate along the edge lies in [start, end], inclusive at both ends; the first covering segment in configuration order wins.<br>**wallWhereUncovered**: A point no segment covers is a no-slip wall with no segment.<br>**wallBehindSolid**: A point whose cell behind is SOLID is a no-slip wall with no segment, whatever segment the configuration puts there.<br>**prescribedVelocity**: A velocity inlet with explicit components takes them, a missing one read as zero; otherwise its magnitude is decomposed normal to the edge, pointing into the domain. A wall and a pressure outlet prescribe no velocity. A fixed-flow outlet carries its stated velocity outward and zero tangentially, or zero when it states none: the share of such a segment is the velocity layer's to resolve.<br>**ventsOnTheirRoomEdge**: On an obstacle face the same rules hold for the vents of that face of that obstacle, and a vent's condition is the one its segment prescribes on the domain edge the face plays to the room (ROOM_EDGE_OF_FACE: an obstacle's top face plays the bottom edge), so the sign of a vent's velocity follows that table.<br>**readOnly**: Frozen: a layer reads it and never writes it. |
| `EdgeSolidMask` | FieldArray | [faces] | bool8 | rowMajorContiguous | one | `faces: Natural` | - |
| `FaceDrift` | - | - | - | - | - | `u: UFaceSpeed`<br>`v: VFaceSpeed` | **finite**: Every value is finite. |
| `FaceVelocities` | StaggeredLayout | - | - | - | - | `u: UFaceSpeed`<br>`v: VFaceSpeed` | **readOnlyCopies**: Both arrays are read-only, contiguous copies that own their data: a read-only view of an array its owner could still write is not one.<br>**finite**: Every value is finite.<br>**imbalanceBounded**: When the flow solve stopped by its error-estimate rule, each cell's mass imbalance on these faces and the signed sum over the domain are within REQ-S04's tolerances, which is what bounds the drift of a uniform concentration (REQ-T11). |
| `FieldArray` | - | - | - | rowMajorContiguous | - | `grid: Grid` | **siUnits**: SI throughout: metres, seconds, kilograms, pascals. No CGS, no imperial unit and no implicit conversion; every value in the configuration is SI.<br>**coordinateSystem**: The origin is the bottom-left of the domain. x increases left to right with the last index i, y bottom to top with the index j before it, and gravity acts in -y. The same in the mesh, the boundaries, the solvers and the visualisation. |
| `FlowState` | - | - | - | - | - | `faces: FaceVelocities`<br>`p: CellPressure`<br>`turbulence: TurbulenceState[0..1]`<br>`regime: String`<br>`stopReason: String[0..1]`<br>`outer: Natural` | **stoppedByItsRule**: A state whose stop reason is not its stopping rule's is never handed to a consumer: a solve that reached max_simple_iter leaves its steady checkpoint and is refused, naming the state, the stop reason and the outer count, and a solve whose fields went non-finite leaves no state at all.<br>**finiteCopies**: Every array is a read-only, C-contiguous float64 copy of the grid's shape, finite; k, eps and the eddy viscosity all or none. |
| `ForceSeries` | FieldArray | [steps] | float64 | rowMajorContiguous | N/m | `steps: Natural` | - |
| `FrameStack` | FieldArray | [frames, grid.ny, grid.nx] | float64 | rowMajorContiguous | m^-3 | `frames: Natural` | - |
| `Grid` | - | - | - | - | - | `nx: Natural`<br>`ny: Natural`<br>`x: XFaceLengths`<br>`y: YFaceLengths`<br>`xc: XCellLengths`<br>`yc: YCellLengths`<br>`dx_cell: XCellLengths`<br>`dy_cell: YCellLengths`<br>`dx_face: XFaceLengths`<br>`dy_face: YFaceLengths`<br>`cell_type: CellClassification`<br>`dx: LengthValue`<br>`dy: LengthValue`<br>`stretch_ratio_x: Real`<br>`stretch_ratio_y: Real`<br>`min_spacing_x: LengthValue`<br>`min_spacing_y: LengthValue`<br>`is_uniform: Boolean` | **atLeastOneCell**: nx and ny are both at least 1.<br>**extentExactAtTheLastFace**: The first face of each axis is at 0 and the last at the room's width or height exactly, not to within accumulated rounding.<br>**centresAreFaceMidpoints**: Every cell centre is the midpoint of its two faces, so a face value averaged from its two centres, or a centre value from its two faces, is second-order accurate on any mesh of the module; the staggered layout's face-to-centre average depends on it.<br>**stretchingPerAxis**: Each axis is uniform, clustered toward both walls by a geometric ratio mirrored about its midpoint (the ratio or the wall-adjacent width given, the other derived from the cell count), or clustered between breakpoints, whose faces the loader derives and the mesh takes as they are, each breakpoint a face and never the uniform path. An axis at the ratio 1 without breakpoints is the uniform construction bit for bit.<br>**obstacleRule**: A cell is SOLID when its centre lies in an obstacle's bounds, to within OBSTACLE_EDGE_TOLERANCE (1e-9) of the cell's width on each edge, so an edge drawn through a centre does not depend on the centre's last ulp. This one rule gives the cells an obstacle makes SOLID, which the cell classification and the vents' faces both read.<br>**boundaryRing**: The outermost cells that are not SOLID are BOUNDARY. |
| `ImplicitResult` | - | - | - | - | - | `field: ClassField`<br>`iterations: Natural`<br>`converged: Boolean`<br>`leftover: Real` | **keepsTheSign**: A non-negative starting field gives a non-negative field at any step, and at the sweep cap.<br>**leftoverIsTheResidualSum**: The leftover is the step times the sum over the cells of the returned field's residual, zero in SOLID cells: what the unfinished solve took from the total beyond the sink (ADR-016).<br>**convergedMeansTheWholeStop**: converged is true only when the largest residual met the tolerance and, where a bound was given, the leftover is within it. |
| `IntervalPlan` | - | - | - | - | - | `sources: SourceRate[0..*]`<br>`initial: ClassField[0..*]` | **constantOverTheInterval**: Every event starts and ends on an interval boundary, so the sources and the boundary conditions are constant over an interval. |
| `LadderLevels` | RecordArray | [levels] | float64 | rowMajorContiguous | m^-3 | - | - |
| `LayoutScore` | - | - | - | - | - | `latencies: DurationValue[0..*]`<br>`rule: String`<br>`worst: DurationValue`<br>`mean: DurationValue`<br>`coverage: Real[0..1]`<br>`rank: Natural` | **oneUnitSetOneCounting**: Layouts are ranked over one set of units and one counting; two unit sets or two countings are refused, never compared.<br>**frameResolvedFlagged**: A score over maps rebuilt from stored frames says so: its latencies are upper bounds on the step's. |
| `MarchCheckpoint` | - | - | - | - | - | `step: Natural`<br>`time: DurationValue`<br>`fields: ClassField[1..*]`<br>`budgets: MassBudget[1..*]` | **restartsBitwise**: A march continued from it is the uninterrupted march bit for bit: the fields, the budgets and every later frame.<br>**replacedWhole**: The checkpoint file is built whole under a temporary name and moved over the old one, never written in place, so a kill at any point leaves the previous checkpoint readable. |
| `MassBudget` | - | - | - | - | m^-1 | `initial: Real[0..1]`<br>`inflow: Real`<br>`outflow: Real`<br>`source: Real`<br>`deposited_floor: Real`<br>`deposited_ceiling: Real`<br>`deposited_wall: Real`<br>`deposited_obstacle: Real`<br>`current: Real[0..1]`<br>`leftover: Real[0..1]` | **closesToRounding**: initial + inflow + source - outflow - deposited - leftover - current is zero to rounding once every term is booked.<br>**writtenByTheSolverOnly**: Only the transport solver writes the terms, in the step that moves the particles; a restart hands back the totals its checkpoint carried and the solver books onto them.<br>**leftoverWithinTheLimit**: The accumulated leftover of the implicit solve stays below transport.conservation_limit times the particles supplied (REQ-T05). An unknown leftover marks a budget read from a run file written before the term was booked. |
| `ObstacleForceSeries` | - | - | - | - | - | `drag: ForceSeries`<br>`lift: ForceSeries`<br>`strouhal: Real[0..1]` | **coefficientsOverTheDynamicHead**: The coefficients are the forces over 0.5 rho U^2 D.<br>**spectralCheck**: The reading carries the spectrum's peak over the same window and whether the two agree within one resolution D / (U T). |
| `ParticleProperties` | - | - | - | - | - | `classes: Natural`<br>`settlingVelocity: SpeedValue[1..*]`<br>`diffusionCoefficient: DiffusionCoefficientValue[1..*]`<br>`depositionVelocity: SpeedValue[1..*]`<br>`hepaEfficiency: Real[1..*]` | **settlingPositiveDownward**: A settling velocity is in metres per second, positive downward (Stokes drag with the Cunningham slip correction, REQ-T03).<br>**diffusionPositive**: A Brownian diffusion coefficient is positive, square metres per second (REQ-T04).<br>**depositionNonNegative**: A deposition velocity is non-negative, by surface: floor, ceiling or wall. The floor's value includes settling, which the transport solver must not add again (ADR-011 D, REQ-T09).<br>**efficiencyIsAFraction**: A HEPA collection efficiency lies between 0 and 1 (REQ-T10). |
| `PeakTimes` | RecordArray | [spots, points] | float32 | rowMajorContiguous | s | - | - |
| `PhysicalConstants` | - | - | - | - | - | `gravity: AccelerationValue`<br>`boltzmannConstant: HeatCapacityValue` | **definedOnce**: Each constant is defined in one place, with its unit, and no part defines its own copy; a constant's name and value do not change. |
| `PointCells` | RecordArray | [points, 2] | int64 | rowMajorContiguous | one | - | - |
| `PointFlags` | RecordArray | [points] | bool8 | rowMajorContiguous | one | - | - |
| `PointNames` | RecordArray | [points] | utf8 | rowMajorContiguous | one | - | - |
| `PointPeaks` | RecordArray | [spots, points] | float64 | rowMajorContiguous | m^-3 | - | - |
| `PointPositions` | RecordArray | [points, 2] | float64 | rowMajorContiguous | m | - | - |
| `ReachTimes` | RecordArray | [spots, points, levels] | float32 | rowMajorContiguous | s | - | - |
| `Recirculation` | - | - | - | - | - | `intake_u: UFaceMask`<br>`intake_v: VFaceMask`<br>`discharge_u: UFaceMask`<br>`discharge_v: VFaceMask`<br>`passed: Real` | **passedIsAFraction**: One less the class's HEPA efficiency when the discharge is filtered, else one. |
| `RecordArray` | FieldArray | - | - | rowMajorContiguous | - | `spots: Natural`<br>`points: Natural`<br>`levels: Natural` | - |
| `ReleaseRecord` | - | - | - | - | - | `format: String`<br>`channel: Natural`<br>`channel_diameter: Real`<br>`channel_classes: Natural[1..*]`<br>`counting: String`<br>`class_limit: Real`<br>`release_onset: Real`<br>`release_duration: Real`<br>`release_emission: Real[1..*]`<br>`lowest_floor: Real`<br>`size_range: Real[2]`<br>`levels_per_decade: Natural`<br>`default_floor: Real`<br>`counter_flow_rate: Real`<br>`counter_sample_time: Real`<br>`counter_count: Real`<br>`tolerance: Real`<br>`hold: Real`<br>`cap: Real`<br>`spacing: Real`<br>`output_interval: Natural`<br>`grid: Natural[2]`<br>`batch_sha256: String`<br>`base_sha256: String`<br>`scenario_sha256: String`<br>`flow_fingerprint: String`<br>`flow_stop_reason: String`<br>`flow_outer: Natural`<br>`flow_rule_version: Natural`<br>`flow_sha256: String`<br>`commit: String`<br>`levels: LadderLevels`<br>`spot_box: SpotBoxes`<br>`spot_centre: SpotPositions`<br>`spot_name: SpotNames`<br>`spot_extra: SpotFlags`<br>`spot_run_end: SpotTimes`<br>`spot_capped: SpotFlags`<br>`spot_frame_interval: SpotTimes`<br>`point_cell: PointCells`<br>`point_centre: PointPositions`<br>`point_name: PointNames`<br>`point_configured: PointFlags`<br>`first_reach: ReachTimes`<br>`peak: PointPeaks`<br>`peak_time: PeakTimes`<br>`room_last_above: RoomTimes`<br>`room_peak: SpotLevels`<br>`room_peak_time: SpotTimes` | **levelsSpanTheLadder**: levels rise strictly, levels_per_decade to a decade, from lowest_floor over the largest size to at least class_limit over the smallest.<br>**spotsAreInTheAir**: Every spot's box holds at least one cell centre, and none of its cells is SOLID or within the standoff of an inlet or outlet face; its centre is the box's.<br>**pointsAreTheCandidatesThenTheSensors**: point_cell is placement.candidates over the placement section's mountable set, in row-major order, then the configured sensors' cells in the configuration's order; point_configured and point_name mark the second part.<br>**reachIsNeverOrWithinTheRun**: Each first_reach is +inf (never reached) or a time from 0 to the spot's spot_run_end, and it does not fall as the level rises.<br>**reachedExactlyUpToThePeak**: A level is reached at a point exactly when it is at or below the point's peak; peak_time is +inf where the peak is zero and otherwise no earlier than the reach of any level at or below the peak.<br>**roomIsNeverOrWithinTheRun**: Each room_last_above is -inf (no air cell ever at or above) or a time from 0 to spot_run_end; it does not rise as the level rises, and it is finite exactly when the level is at or below room_peak. room_peak_time is the last of the run's frames at room_peak.<br>**cappedRunsReachTheCap**: A spot flagged capped ran to the cap: its run ends within one frame of the cap less the release's start. A spot not flagged kept every air cell below class_limit over the largest size for at least hold before its run's end. |
| `ResidualSeries` | FieldArray | [outer] | float64 | rowMajorContiguous | one | `outer: Natural` | - |
| `RoomTimes` | RecordArray | [spots, levels] | float64 | rowMajorContiguous | s | - | - |
| `ScenarioTimeline` | - | - | - | - | - | `events: TimelineEvent[0..*]`<br>`runEnd: DurationValue` | **inTimeOrder**: The events are in the order of their starts, and each ends at or before the run's end.<br>**intervalsAtEventBoundaries**: The intervals derived from it cover the run from 0 to its end without gaps, and their boundaries are every event's start and end: an event is active from its start and has expired at its end, and none starts or ends inside an interval.<br>**flowStatesByTheVelocityKeys**: An interval's flow state is keyed by a fingerprint of the segment keys the velocity layer reads, over the segments in configuration order with contiguous pieces of one segment joined, so an event that changes only what the transport reads adds no flow state. |
| `SchemeInputs` | - | - | - | - | - | `flux_u: UFaceVolumeRate`<br>`flux_v: VFaceVolumeRate`<br>`conductance_u: UFaceVolumeRate`<br>`conductance_v: VFaceVolumeRate`<br>`sink: CellVolumeRate` | **conductanceNonNegative**: A conductance is non-negative, and zero on a face nothing diffuses across.<br>**sinkNonNegative**: The sink is non-negative. |
| `SensorLayout` | - | - | - | - | - | `cells: Natural[0..*]`<br>`surfaces: String[1..*]` | **onTheCandidates**: Every position is a candidate: a cell that is not SOLID, within the standoff of a named surface's faces to the room, or a stand cell whose centre's height above the floor lies in the configured band with no SOLID cell below it; never a cell with a face on an opening or within the standoff of one, or inside or within the standoff of a source box, under any scored scenario.<br>**distinctCells**: No cell twice, none SOLID and none off the grid. |
| `SensorReadings` | - | - | - | - | - | `steps: StepIndex`<br>`times: TimeAxis`<br>`readings: SensorSeries`<br>`channels: SensorSeries[0..1]` | **everyStep**: No step is missing: the readings are appended at each frame and before each checkpoint, so a restart leaves no gap. |
| `SensorSeries` | FieldArray | [steps, series, sensors] | float64 | rowMajorContiguous | m^-3 | `steps: Natural`<br>`series: Natural`<br>`sensors: Natural` | - |
| `SourceRate` | CellField | [grid.ny, grid.nx] | float64 | rowMajorContiguous | m^-3/s | - | **nonNegative**: No value is below zero.<br>**noneInSolid**: No SOLID cell holds a source.<br>**finite**: Every value is finite. |
| `SpotBoxes` | RecordArray | [spots, 4] | float64 | rowMajorContiguous | m | - | - |
| `SpotFlags` | RecordArray | [spots] | bool8 | rowMajorContiguous | one | - | - |
| `SpotLevels` | RecordArray | [spots] | float64 | rowMajorContiguous | m^-3 | - | - |
| `SpotNames` | RecordArray | [spots] | utf8 | rowMajorContiguous | one | - | - |
| `SpotPositions` | RecordArray | [spots, 2] | float64 | rowMajorContiguous | m | - | - |
| `SpotTimes` | RecordArray | [spots] | float64 | rowMajorContiguous | s | - | - |
| `StableStep` | - | - | - | - | - | `seconds: DurationValue` | **positive**: Above zero. |
| `StaggeredLayout` | - | - | - | - | - | `u: UFaceArray`<br>`v: VFaceArray`<br>`centred: CellField[0..*]` | **float64RowMajor**: Every array is float64, row-major and contiguous; a freshly allocated set is zero.<br>**onePairOneMesh**: A u and a v are a staggered pair only when their shapes describe one mesh: u [ny, nx + 1] with v [ny + 1, nx]. Any other pair is refused.<br>**centreAverage**: A face field is averaged to the centres by the plain mean of a cell's two faces, u_c[j, i] = (u[j, i] + u[j, i + 1]) / 2 and v_c[j, i] = (v[j, i] + v[j + 1, i]) / 2, with no width weighting: the centres are face midpoints (Grid), so the mean is second order on any mesh and reproduces a field linear in the coordinate.<br>**noDiscretisation**: The layout computes no flux, gradient or coefficient. |
| `StepIndex` | FieldArray | [rows] | int64 | rowMajorContiguous | one | `rows: Natural` | - |
| `SweepCounts` | - | - | - | - | - | `steps: StepIndex`<br>`sweeps: SweepSeries`<br>`capped: CappedSeries` | - |
| `SweepSeries` | FieldArray | [steps, classes] | int32 | rowMajorContiguous | one | `steps: Natural`<br>`classes: Natural` | - |
| `TimeAxis` | FieldArray | [rows] | float64 | rowMajorContiguous | s | `rows: Natural` | - |
| `TimeStep` | - | - | - | - | - | `seconds: DurationValue` | **withinTheStableStep**: Finite, above zero and no larger than the stable step of the same faces (REQ-N01). |
| `TimelineEvent` | - | - | - | - | - | `name: String`<br>`startsAt: DurationValue`<br>`duration: DurationValue[0..1]`<br>`change: String` | - |
| `TransportFrames` | - | - | - | - | - | `steps: StepIndex`<br>`times: TimeAxis`<br>`fields: FrameStack[1..*]`<br>`budgets: BudgetRows` | **frameCadence**: A frame is stored at step 0, every solver.output_interval steps and at the last step.<br>**readBackBitwise**: Arrays are stored as little-endian float64 and read back bit for bit, so a run file written before a change still restarts after it. |
| `TurbulenceState` | - | - | - | - | - | `k: TurbulentKineticEnergy`<br>`eps: DissipationRate`<br>`nuT: EddyViscosity` | **positiveInAir**: k and eps are positive and finite at every non-SOLID cell after every outer iteration, and the eddy viscosity non-negative and finite there (REQ-S15). Nothing is clipped: a step that would leave a value at or below zero raises, naming the outer iteration and the least value.<br>**wallFloor**: At a wall cell eps is held at C_mu^(3/4) k^(3/2) / (kappa y_P) and the production given, the law of the wall evaluated no closer than the floor y*_0 (Y_STAR_FLOOR, the root of kappa y = ln(E y) above 1 / kappa, 11.528 with kappa 0.41 and E 9.793), where it meets the linear sublayer (REQ-S17, ADR-012 B). |
| `TurbulentKineticEnergy` | CellField | [grid.ny, grid.nx] | float64 | rowMajorContiguous | m^2/s^2 | - | - |
| `UFaceArray` | FieldArray | [grid.ny, grid.nx + 1] | - | rowMajorContiguous | - | - | - |
| `UFaceCode` | UFaceArray | [grid.ny, grid.nx + 1] | int32 | rowMajorContiguous | one | - | - |
| `UFaceConcentration` | UFaceArray | [grid.ny, grid.nx + 1] | float64 | rowMajorContiguous | m^-3 | - | - |
| `UFaceMask` | UFaceArray | [grid.ny, grid.nx + 1] | bool8 | rowMajorContiguous | one | - | - |
| `UFaceParticleRate` | UFaceArray | [grid.ny, grid.nx + 1] | float64 | rowMajorContiguous | m^-1/s | - | - |
| `UFaceSpeed` | UFaceArray | [grid.ny, grid.nx + 1] | float64 | rowMajorContiguous | m/s | - | - |
| `UFaceVolumeRate` | UFaceArray | [grid.ny, grid.nx + 1] | float64 | rowMajorContiguous | m^2/s | - | - |
| `VFaceArray` | FieldArray | [grid.ny + 1, grid.nx] | - | rowMajorContiguous | - | - | - |
| `VFaceCode` | VFaceArray | [grid.ny + 1, grid.nx] | int32 | rowMajorContiguous | one | - | - |
| `VFaceConcentration` | VFaceArray | [grid.ny + 1, grid.nx] | float64 | rowMajorContiguous | m^-3 | - | - |
| `VFaceMask` | VFaceArray | [grid.ny + 1, grid.nx] | bool8 | rowMajorContiguous | one | - | - |
| `VFaceParticleRate` | VFaceArray | [grid.ny + 1, grid.nx] | float64 | rowMajorContiguous | m^-1/s | - | - |
| `VFaceSpeed` | VFaceArray | [grid.ny + 1, grid.nx] | float64 | rowMajorContiguous | m/s | - | - |
| `VFaceVolumeRate` | VFaceArray | [grid.ny + 1, grid.nx] | float64 | rowMajorContiguous | m^2/s | - | - |
| `VelocityConditions` | - | - | - | - | - | `u: UFaceSpeed`<br>`v: VFaceSpeed`<br>`prescribedU: UFaceMask`<br>`prescribedV: VFaceMask` | **directOnTheFaces**: Dirichlet values are written on the staggered components at the wall's own location, with no ghost cell; nothing is written outside the domain and nothing to the pressure (REQ-S12).<br>**wallsAtZero**: A wall, a SOLID cell behind an edge face included, prescribes zero normal velocity; a moving wall its tangential speed.<br>**fixedFlowResolved**: A fixed-flow outlet is Dirichlet in both components: its stated outward velocity, or the equal share of the discrete inflow less the stated outflow over the faces of the segments that state none, and zero tangentially. It is neither a pressure outlet nor inflow (REQ-S18).<br>**balancedOnTheFaces**: With every outlet stating its velocity and no pressure outlet, the stated outflow equals the inflow on the mesh's faces to MESH_BALANCE_TOLERANCE (1e-12) relative, and a recirculating vent's flow its intake's. |
| `VelocityStepSeries` | FieldArray | [steps] | float64 | rowMajorContiguous | m/s | `steps: Natural` | - |
| `ViscosityStepSeries` | FieldArray | [steps] | float64 | rowMajorContiguous | m^2/s | `steps: Natural` | - |
| `WallFriction` | - | - | - | - | - | - | - |
| `XCellLengths` | FieldArray | [grid.nx] | float64 | rowMajorContiguous | m | - | - |
| `XFaceLengths` | FieldArray | [grid.nx + 1] | float64 | rowMajorContiguous | m | - | - |
| `YCellLengths` | FieldArray | [grid.ny] | float64 | rowMajorContiguous | m | - | - |
| `YFaceLengths` | FieldArray | [grid.ny + 1] | float64 | rowMajorContiguous | m | - | - |

## What each item is

- `AdvectiveFlux`: The particles each face carries per second per metre of depth: the face's volume flux times a face concentration, the limited QUICK value between two cells (REQ-T12).
- `AlertTable`: The run file's /transport/alerts/ group (ADR-015 C): one row per alert, the sensor names and the counting as attributes, replaced whole at each write. Its columns and the rule that opens and closes an alert are the alert monitor's slice.
- `ArrivalMaps`: Per contaminating event, counter channel and cell, the first step time at or after the event's onset at which the cell's channel was at or above its threshold: [events, channels, ny, nx], seconds.
- `ArrivalRecord`: The run file's /arrival/ group (ADR-015 D): the class thresholds, the events' names and onsets, and the arrival maps, with how they were counted. Infinite where a cell that is not SOLID was not reached; NaN in a SOLID cell.
- `BudgetRows`: The budgets stored with the frames: [frames, classes, terms], the terms named by the dataset's attribute in the order initial, inflow, outflow, source, deposited_floor, deposited_ceiling, deposited_wall, deposited_obstacle, current, leftover. An unknown term is stored as NaN.
- `CappedSeries`: Whether each class's implicit solve stopped at its sweep cap, per step: [steps, classes].
- `CellClassification`: A class per cell, FLUID 0, SOLID 1 or BOUNDARY 2: shape [ny, nx], int32.
- `CellField`: A field with one value per cell: shape [ny, nx], row-major, contiguous, float64 (SYSTEM.md 3.3, array conventions). Every module that makes, passes or receives a field array follows it.
- `CellPressure`: The pressure at the cell centres, pascals, a gauge relative to the solve's datum.
- `CellVolumeRate`: A volume rate per metre of depth in each cell, square metres per second.
- `ClassField`: The number concentration of one particle size class at the cell centres, particles per cubic metre.
- `ClearScore`: For a layout: each all-clear unit's clear time, the room's clear time with the cell that sets it, and the premature interval between them, frame-resolved with the frame spacing stated (REQ-A07; src/placement.py, ClearUnits and ClearScore).
- `ConcentrationFaces`: The scalar conditions of one particle class on every staggered face (src/boundary_concentration.py, ADR-011 E): data the transport solver applies. The boundary layer imposes nothing itself and reads no concentration field.
- `Configuration`: The validated, read-only parameter set of a run (src/config.py; REQ-C01, REQ-C02, REQ-C03): every parameter a part reads comes from it, in SI units. Its attributes are grouped by the function that reads them; each group names its keys' meaning, and what the keys are called is the code's.
- `ConvergenceRecord`: How a solve converged (REQ-V04): the residual at every outer iteration, the velocity steps and, with the turbulence model, the eddy-viscosity steps, the stopping rule's name, version and the values it read at the stop. Kept with the state it belongs to: the run file writes it beside every flow state it stores, on every backend, and reads it back with the state (src/solver_staggered.py, ConvergenceRecord; src/io_manager.py, the flow state's convergence group).
- `DeviceClaim`: Which run holds the device, from when; held by one run at a time; released when the run ends or its process dies (src/device_lock.py, DeviceLock, hold_for_device and inherited_fd; prompt 107).
- `DissipationRate`: Its dissipation rate eps per unit mass at the cell centres, m^2/s^3.
- `EddyViscosity`: The kinematic eddy viscosity nu_t of a flow state at the cell centres, square metres per second. Absent for a laminar flow state, which is the laminar step bit for bit (REQ-S16).
- `EdgeCellInputs`: The edge-cell inputs of one domain edge (src/staggered.py, edge_cell_inputs): the cell-centre coordinates along the edge in the storage order of its faces (xc on the bottom and top edges, yc on the left and right) and, for each, whether the cell behind the face is SOLID. Derived once from the grid, so that every boundary layer asks the registry the same question and none can disagree about which faces an edge has or which of them sit behind an obstacle (REQ-S12.1). An obstacle face's counterpart (obstacle_face_inputs) gives the faces between the obstacle's cells and a cell that is not SOLID on that side, in order along the face, never a domain-edge face, with their coordinates and widths; every vent layer reads a vent's faces from it.
- `EdgeCoordinates`: A position along a domain edge or an obstacle face for each of its faces, metres.
- `EdgeCoverage`: For each face along a domain edge or an obstacle face (src/boundary_registry.py): the segment that covers it, the first covering one in configuration order, its condition (type, prescribed normal and tangential velocity), a wall where none covers it, and a wall behind a SOLID cell. Read-only. The one derivation every boundary layer reads (REQ-S12.1).
- `EdgeSolidMask`: A true or false mark for each face of a domain edge: the cell behind it is SOLID.
- `FaceDrift`: A per-class drift velocity from an external force (REQ-T06, ADR-007), shaped as the face velocities are. Absent in v1, which reads as zero.
- `FaceVelocities`: The face velocities of a flow state on their staggered storage locations (REQ-S13), which the transport solver advects with: the fluxes continuity was enforced on, not a reconstruction from the cell means.
- `FieldArray`: A NumPy array that crosses between two parts. The cross-cutting concerns of docs/SYSTEM.md section 3.3 are held here, so that every array item carries them: the layout is bound and no specialization can state another, and each concrete array states its shape, its element type and its unit.
- `FlowState`: A solved flow state (src/solver_staggered.py, FlowState): its faces, the cell-centred pressure and, with the turbulence model, k, eps and the eddy viscosity; the regime solved; the stop reason; the outer iteration count. Frozen: read-only C-contiguous float64 copies, finite. FlowStatePort carries it in place of the faces and the eddy viscosity it carried before (prompt 117).
- `ForceSeries`: A force per metre of depth at each time step, N/m: [steps], float64.
- `FrameStack`: One class's stored fields, a frame per row: [frames, ny, nx], dataset C_k.
- `Grid`: The structured mesh a run is solved on (src/mesh.py): nx cells along x and ny along y, each cell FLUID, SOLID or BOUNDARY. A SOLID cell is an obstacle's; the BOUNDARY ring is the outermost cells, which hold air. Per axis: the face coordinates, with the domain's extent exact at the last face; the cell centres and widths; the face-to-centre distances a diffusive flux divides by; and the stretching, uniform, clustered toward both walls, or between breakpoints (REQ-S11). It holds no field value.
- `ImplicitResult`: What the implicit solve of diffusion and the deposition sink returns (src/scalar_scheme.py): the field, how the solve ended and its leftover.
- `IntervalPlan`: What the scenario manager gives the march for one interval between event boundaries (src/scenarios.py, ADR-014 A): the interval's start and end, the fingerprint of its flow state, each class's source rate at its start, and the initial fields of a run that has them.
- `LadderLevels`: The ladder's levels, ascending: particles per cubic metre per unit release.
- `LayoutScore`: For a layout over a set of runs: each sensor's detection latency per run, the rule it was ranked by (worst case, mean, coverage within a stated time) and its rank (REQ-A05; src/placement.py, Units, Score, Layout and rank).
- `MarchCheckpoint`: The checkpoint file's /checkpoint/ group: the march's step and time, the class fields and budgets, the fingerprint of the flow state it was marching on, the start of the plan it stepped, and the named arrays the march carries besides (the alert monitor's, the arrival maps' and a clean-out's recovery tracker's).
- `MassBudget`: The particle count of one class as the transport solver books it (ADR-011 F, ADR-016), every term in particles per metre of depth. The deposited terms are cumulative by surface; inflow and outflow count the domain faces and the vent faces.
- `ObstacleForceSeries`: The drag and the lift on one named obstacle at every step of a time-accurate solve (src/forces.py, ADR-014 F), and the Strouhal reading derived from the lift.
- `ParticleProperties`: The transport properties of each particle size class (src/particles.py), one value per class, from the configured sizes and fluid properties.
- `PeakTimes`: The first time each point's peak was read, seconds; float32 as ReachTimes.
- `PhysicalConstants`: Gravity and the Boltzmann constant, each named with its SI unit and defined once, in src/constants.py (REQ-C04). The reference air properties are not held here: the air's density, viscosity, temperature and mean free path at the reference conditions are configuration, the fluid group (FluidAndParticleSettings), which is the one place REQ-C04 asks them defined.
- `PointCells`: Each point's cell, (j, i): its row and its column on the grid.
- `PointFlags`: A true or false mark per point.
- `PointNames`: A configured sensor's name, empty for a candidate, UTF-8.
- `PointPeaks`: Each point's highest reading per unit release, particles per cubic metre.
- `PointPositions`: Each point's cell centre, x and y, metres.
- `ReachTimes`: The first time each point's reading per unit release reaches each level, seconds from the release's start; float32, to keep the record small (its resolution is the frame spacing).
- `Recirculation`: One discharge vent that returns what its intake draws, for one class (ADR-014 J): the two vents' faces and the fraction passed.
- `RecordArray`: A dataset of the release record: shaped on its release spots, its points and its levels, not on the grid. The record is one HDF5 file; each dataset sits at the file's root under its member's name in ReleaseRecord, and carries its unit as the attribute "unit".
- `ReleaseRecord`: The release batch's file (REQ-D01; src/release_batch.py): for the normal operation flow state, a release of one unit (the equipment dust scenario's own: its emission per class for its duration) at each release spot, read at every point of the candidate set and at the configured sensors, on the cumulative channel the attribute channel names. Every reading is per unit release: a release of size s reads s times it, since transport is linear and the room's background is zero. Every time is in seconds from the release's start, read from the run's stored frames. Never reached is +inf for a point's time, and no air cell ever at or above is -inf for the room's. The page of prompt 113 reads this item and nothing else of the batch. The flow state the runs read is named by its stop, outer count, rule version (0 for a rule without versions) and its file's SHA-256 (prompt 120, AUD-14): the page's data is made only from records whose flow stopped by the room's rule.
- `ResidualSeries`: A scaled residual per outer iteration, dimensionless: [outer], float64.
- `RoomTimes`: At each level, the last time any air cell was at or above it, seconds.
- `ScenarioTimeline`: The events of a scenario in time order, each with its start, its duration or none for an initial state, and the change it makes (a boundary state or a source); the run's end. IntervalPlan is derived from it (src/scenarios.py, ScenarioManager; ADR-014 A and B).
- `SchemeInputs`: What the transport solver forms and hands the shared scalar scheme for one class and one step: the face volume fluxes with the flux of every face that carries none set to zero, the face conductances of diffusion, and the deposition sink.
- `SensorLayout`: A set of sensor positions on the candidate set the configuration allows (the mountable surfaces, stands from the configured lower bound), each with its cell (src/placement.py, candidates and Layout).
- `SensorReadings`: The run file's /transport/sensors/ group: every sensor's reading at every step from step 0, each class's own concentration and beside it each counter channel's cumulative sum, with the sensor names.
- `SensorSeries`: A reading per step, per class or channel, per sensor: [steps, series, sensors].
- `SourceRate`: The rate at which a release adds particles of one class, particles per cubic metre per second, constant over an interval. A class with no active source has none, which is the step without the term.
- `SpotBoxes`: Each spot's release box: x_start, x_end, y_start, y_end, metres.
- `SpotFlags`: A true or false mark per spot.
- `SpotLevels`: A reading per spot, particles per cubic metre per unit release.
- `SpotNames`: Each spot's name, dust_x<cm>_y<cm> from its box's lower-left corner, UTF-8.
- `SpotPositions`: Each spot's box centre, x and y, metres.
- `SpotTimes`: A time per spot, seconds from the release's start.
- `StableStep`: The largest time step the explicit advection may take on a face field, in seconds (REQ-N01): transport.cfl_number over the largest, over the cells that are not SOLID, of the sum of the two directional rates, with the class's settling and any drift in the face velocities. Infinite when nothing moves.
- `StaggeredLayout`: The arrangement of the fields on the grid (src/staggered.py): u on the vertical faces [ny, nx + 1], v on the horizontal faces [ny + 1, nx], pressure and every scalar at the cell centres [ny, nx], float64, row-major contiguous. This item is the 2D design constraint REQ-S07: the staggered (MAC) arrangement of this implementation, not a property a 3D mesh must share. FaceVelocities specialises it.
- `StepIndex`: The step numbers of a series, one per row: int64, increasing.
- `SweepCounts`: The run file's /transport/sweeps/ group (ADR-018 I): each class's sweep count and cap flag at every step from step 1. A file written before the group reads as counts unknown.
- `SweepSeries`: Each class's Jacobi sweeps in its implicit solve, per step: [steps, classes], int32.
- `TimeAxis`: The simulated times of a series, one per row, in seconds.
- `TimeStep`: The step one call advances a class by, in seconds.
- `TimelineEvent`: One event of a scenario's timeline (src/config.py, EventSpec): its name, its start, its duration or none for an initial state, and the change it makes.
- `TransportFrames`: The run file's /transport/ group (ADR-014 D): the frames of every class with their steps and times, and the budgets beside them. It grows by appending and keeps the keys of the animation's history (steps, times, C_k).
- `TurbulenceState`: k, eps and the kinematic eddy viscosity of a solve at the cell centres (src/turbulence.py, ADR-012 A and C): float64 [ny, nx], read-only, zero in SOLID cells. The model builds the eddy viscosity as C_mu k^2 / eps; the coupled solve hands on its under-relaxed one.
- `TurbulentKineticEnergy`: The turbulent kinetic energy k per unit mass at the cell centres, m^2/s^2.
- `UFaceArray`: One value per vertical face, where u is stored: shape [ny, nx + 1].
- `UFaceCode`: A small integer code on each vertical face.
- `UFaceConcentration`: A number concentration on each vertical face, particles per cubic metre.
- `UFaceMask`: A true or false mark on each vertical face.
- `UFaceParticleRate`: Particles per second per metre of depth through each vertical face.
- `UFaceSpeed`: A speed on each vertical face, positive in +x.
- `UFaceVolumeRate`: A volume rate per metre of depth on each vertical face, square metres per second: a face's volume flux (its velocity times its length), or a diffusive conductance (a diffusivity times the face's length over the distance between the two cell centres).
- `VFaceArray`: One value per horizontal face, where v is stored: shape [ny + 1, nx].
- `VFaceCode`: A small integer code on each horizontal face.
- `VFaceConcentration`: A number concentration on each horizontal face, particles per cubic metre.
- `VFaceMask`: A true or false mark on each horizontal face.
- `VFaceParticleRate`: Particles per second per metre of depth through each horizontal face.
- `VFaceSpeed`: A speed on each horizontal face, positive in +y.
- `VFaceVolumeRate`: The same on each horizontal face.
- `VelocityConditions`: Per face of the staggered layout, the prescribed velocity the velocity boundary layer and the vents impose (src/boundary_staggered.py, src/boundary_vents.py), from EdgeCoverage, walls at zero: the normal components on the domain-edge faces and the vents' faces, which are storage locations, and the tangential and pressure-outlet data, which have none on the wall (REQ-S12). Read-only.
- `VelocityStepSeries`: The largest velocity change of each outer iteration in the rule's window, m/s.
- `ViscosityStepSeries`: The largest eddy viscosity change of each outer iteration in the rule's window, m^2/s.
- `WallFriction`: Per wall face, the friction velocity the flow's wall treatment gives at the stop, m/s.
- `XCellLengths`: A length for each cell along x, metres: shape [nx].
- `XFaceLengths`: A length at each face along x, metres: shape [nx + 1].
- `YCellLengths`: A length for each cell along y, metres: shape [ny].
- `YFaceLengths`: A length at each face along y, metres: shape [ny + 1].

## Port definitions

| Port definition | Items | Purpose |
|---|---|---|
| `ArrivalRecordPort` | out `arrival: ArrivalRecord` | The arrival maps of a run, as the record the run file stores. |
| `BudgetPort` | out `budget: MassBudget` (read-only) | A class's budget, whose terms a record stores by name. |
| `ConcentrationConditionsPort` | out `faces: ConcentrationFaces[1..*]` (read-only) | The per-class face conditions. |
| `ConfigurationPort` | out `config: Configuration` (read-only) | The configuration, to a part that reads its own keys of it. |
| `ConstantsPort` | out `constants: PhysicalConstants` (read-only) | The physical constants, to a part that computes with them. |
| `CoveragePort` | out `coverage: EdgeCoverage[0..*]` (read-only) | The coverage of every face of a domain edge or an obstacle face, to a boundary layer. |
| `DeviceClaimPort` | out `claim: DeviceClaim` | The device's claim, taken by a run before it opens the device. |
| `FlowStatePort` | out `solved: FlowState` (read-only)<br>out `convergence: ConvergenceRecord[0..1]` (read-only)<br>out `wallFriction: WallFriction` (read-only) | A flow state its stopping rule stopped, with the convergence record kept with it (prompt 117: FlowState in place of the faces and the eddy viscosity it carried). |
| `GridPort` | out `grid: Grid` (read-only) | The mesh, to a part that shapes its arrays on it. |
| `IntervalPlanPort` | out `plan: IntervalPlan[1..*]` (read-only) | The intervals the march receives from the scenario manager, each with its sources (src/scenarios.py, ScenarioManager.intervals and sources_at). The timeline they are derived from is the manager's own and does not cross to the march (prompt 119; it was carried here beside the intervals by prompt 118). |
| `LayoutPort` | out `layout: StaggeredLayout` (read-only)<br>out `edgeCells: EdgeCellInputs[0..*]` (read-only) | The staggered layout, to a part that makes, passes or reads face and centre arrays on it, with the edge-cell inputs of every domain edge and obstacle face. |
| `ObservedFieldsPort` | out `fields: ClassField[1..*]` (read-only) | The class fields after a step, for an observer that reads them. |
| `ObstacleForcePort` | out `forces: ObstacleForceSeries` | The forces on a named obstacle per step, and the Strouhal reading. |
| `ParticlePropertiesPort` | out `properties: ParticleProperties` (read-only) | The per-class transport properties. |
| `ReleaseRecordPort` | out `record: ReleaseRecord` (read-only) | The release batch's file, to a part that reads it. |
| `ScalarSchemePort` | in `field: ClassField` (read-only)<br>in `inputs: SchemeInputs` (read-only)<br>out `flux: AdvectiveFlux`<br>out `result: ImplicitResult` | The shared scalar scheme as a service: the caller hands a field and what it formed for the step, and receives the advective flux and the implicit solve's result. Neither input is written. |
| `SensorPlacementPort` | out `layout: SensorLayout[0..*]`<br>out `score: LayoutScore[0..*]`<br>out `clear: ClearScore[0..*]` | What placement gives a reader of the run files: a layout, its score over the runs' units and its all-clear reading. |
| `SensorRecordPort` | out `readings: SensorReadings`<br>out `alerts: AlertTable` | What the alert monitor returns to the march: the sensors' readings and the alert table. |
| `TransportRecordsPort` | out `frames: TransportFrames`<br>out `sensors: SensorReadings[0..1]`<br>out `sweeps: SweepCounts`<br>out `alerts: AlertTable[0..1]`<br>out `checkpoint: MarchCheckpoint`<br>in `restored: MarchCheckpoint[0..1]` | What the march writes to the run file and its checkpoint file, and the checkpoint a restart reads back. |
| `TransportStepPort` | in `faces: FaceVelocities` (read-only)<br>in `field: ClassField` (read-only)<br>in `step: TimeStep`<br>in `sources: SourceRate[0..1]` (read-only)<br>in `eddyViscosity: EddyViscosity[0..1]` (read-only)<br>in `drift: FaceDrift[0..1]` (read-only)<br>out `advanced: ClassField`<br>out `budget: MassBudget`<br>out `stableStep: StableStep` | One explicit step of one particle class, as a service: the march hands the faces, the class's field and the step, with the sources, the eddy viscosity and a drift where there are any, and receives the new field, the class's budget and the stable step of the faces. |
| `TurbulenceStatePort` | out `turbulence: TurbulenceState` (read-only) | The turbulence model's k, eps and eddy viscosity, to the solve that couples them. |
| `VelocityConditionsPort` | out `conditions: VelocityConditions` (read-only) | The velocity conditions on the staggered faces, to a part that imposes, reads or keeps them. |

## Interface definitions

| Interface | Ends | Contract |
|---|---|---|
| `ArrivalRecordContract` | `provider: ArrivalRecordPort`, `consumer: ~ArrivalRecordPort` | ADR-015 D: the arrival maps are stored as the record the run file defines. |
| `BudgetContract` | `provider: BudgetPort`, `consumer: ~BudgetPort` | ADR-011 F: the budget's terms and their order, which the run file stores by name. |
| `ConcentrationConditionsContract` | `provider: ConcentrationConditionsPort`, `consumer: ~ConcentrationConditionsPort` | ADR-011 E: the boundary layer hands data, and the transport solver forms the fluxes. |
| `ConfigurationContract` | `provider: ConfigurationPort`, `consumer: ~ConfigurationPort` | REQ-C01: a part takes its parameters from the configuration and defines none of its own. |
| `ConstantsContract` | `provider: ConstantsPort`, `consumer: ~ConstantsPort` | REQ-C04: a part computes with the constants defined once and defines none of its own. |
| `CoverageContract` | `provider: CoveragePort`, `consumer: ~CoveragePort` | REQ-S12.1: the interpretation of the boundary segments is made once and every boundary layer reads it. |
| `FlowStateContract` | `provider: FlowStatePort`, `consumer: ~FlowStatePort` | REQ-S13: the transport is advected by the faces the flow solver enforced continuity on; REQ-V04: a state is kept with its convergence record. |
| `GridContract` | `provider: GridPort`, `consumer: ~GridPort` | Every array a part makes or receives is shaped on the one mesh of the run. |
| `IntervalPlanContract` | `provider: IntervalPlanPort`, `consumer: ~IntervalPlanPort` | ADR-014 A: the event model is the scenario manager's; the march steps what it is given. |
| `LayoutContract` | `provider: LayoutPort`, `consumer: ~LayoutPort` | REQ-S07: every face and centre array a part makes or receives is arranged as the layout says, and every boundary layer reads an edge's faces from the one derivation (REQ-S12.1). |
| `ObservedFieldsContract` | `provider: ObservedFieldsPort`, `observer: ~ObservedFieldsPort` | REQ-A06: the monitor reads the fields the march hands it and never writes them. |
| `ObstacleForceContract` | `provider: ObstacleForcePort`, `consumer: ~ObstacleForcePort` | ADR-014 F: the forces a time-accurate run records per step are the gauge's, by the predictor's stencils. |
| `ParticlePropertiesContract` | `provider: ParticlePropertiesPort`, `consumer: ~ParticlePropertiesPort` | REQ-T03, REQ-T04, REQ-T09, REQ-T10: one source of each class's properties. |
| `ReleaseRecordContract` | `provider: ReleaseRecordPort`, `reader: ~ReleaseRecordPort` | REQ-D01 and REQ-D07: a reader of the release record reads what the item states, per unit release, and writes nothing of it. |
| `ScalarSchemeContract` | `scheme: ScalarSchemePort`, `caller: ~ScalarSchemePort` | The face value, the advective flux and the implicit solve, shared with the turbulence model. |
| `SensorRecordContract` | `provider: SensorRecordPort`, `consumer: ~SensorRecordPort` | ADR-015 C: the readings the monitor took are the ones the run file stores. |
| `TransportRecordsContract` | `writer: TransportRecordsPort`, `store: ~TransportRecordsPort` | ADR-014 D: the run file and its checkpoint, from which a killed run continues. |
| `TransportStepContract` | `solver: TransportStepPort`, `march: ~TransportStepPort` | ADR-011 C: one call advances one class one step; the march owns the loop. |
| `TurbulenceStateContract` | `provider: TurbulenceStatePort`, `consumer: ~TurbulenceStatePort` | REQ-S14 and REQ-S15: the coupled solve reads k, eps and the eddy viscosity the model keeps positive. |
| `VelocityConditionsContract` | `provider: VelocityConditionsPort`, `consumer: ~VelocityConditionsPort` | REQ-S12 and REQ-S12.1: every part of the flow solve reads the one set of prescribed face velocities, derived once from the shared coverage, and none writes it. |
