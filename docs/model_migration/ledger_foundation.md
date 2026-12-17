# Migration ledger: the foundation

ADR-019 G asks each slice of the system model for a ledger: every paragraph and table row of the
`docs/SYSTEM.md` text the slice covers, each with where it went. This is migration slice 1's, the
foundation (prompt 116, design `docs/model_migration/slice_foundation.md`). It covers the rows of
REQ-S07, REQ-S11 and REQ-S12.1 in section 2.1, section 2.3's rows (REQ-C01 to REQ-C04), section
3.2's rows for the five modules, section 3.3's concerns, section 3.4's generated rows for the five
modules, and section 4's blocks for `config.py`, `mesh.py`, `staggered.py` and
`boundary_registry.py`. `src/constants.py` has no block of its own in section 4; its definitions
are the 3.2 row, the 3.4 row and REQ-C04.

**How to read it.** Line numbers are those of `docs/SYSTEM.md` at commit 80d225f, the base of this
branch. The branch regenerates section 3's generated regions (the line counts and the digest move
with the docstrings it adds) and changes no other line. A row is one unit of that text: a register
row, a clause of a cascade row, a prose paragraph or part of one, or one or more entries of a
contract's code block. "Opens" quotes the words the unit starts with, so a reader can find it; a
long row or paragraph appears several times, once per clause, with the same lines.

**Destinations**, as in the pilot's ledger (`docs/model_migration/ledger_transport.md`):

- A model element is named by its qualified name. An obligation is named with its identifier and
  the verification case that pins it.
- `docstring:` names the module and the docstrings that say it. Where this slice added the words,
  the row says so; the list is at the end.
- `the code:` names a definition (a name, a constant, a signature) or a committed file.
- `generated view:` is text the tool now derives from the model and the source.
- `archive only` is used for the history of where and when a thing was built, and for nothing
  else.
- A later slice is named where the text is about a part of a module this slice does not model
  inside (the flow solver, the boundaries, the scenarios, the alert monitor and placement, the
  compiled core). Such text has a destination today, a docstring or the code, and the slice named
  will give it its model element.

The text does not leave `docs/SYSTEM.md` in this branch: it leaves when the last slice lands.


## 2.1 and 2.3 Requirements

| Lines | Opens | Destination |
|---|---|---|
| 39 | \| REQ-S07 \| | REQ-S07 `CFD_Requirements::REQ_S07`: the statement is its documentation, the rationale with its dated history the documentation named `rationale`, the Verified By cell the documentation named `verifiedBy`, the status and the kind `ReqMeta`; satisfied by staggered (solver_staggered joins when the flow slice lands); verified by VC-S07-I `CFD_Verification::VC_S07_StaggeredArrangement`, VAL-001 `CFD_Verification::VAL001_Poiseuille`, VAL-002 `CFD_Verification::VAL002_LidDrivenCavity`<br>`CFD_Interfaces::StaggeredLayout` (the design constraint as an item) |
| 43 | \| REQ-S11 \| | REQ-S11 `CFD_Requirements::REQ_S11`: as REQ-S07's row; satisfied by mesh; verified by VC-S11 `CFD_Verification::VC_S11_Stretching`<br>`CFD_Interfaces::Grid::stretchingPerAxis` |
| 45 | \| REQ-S12.1 \| | REQ-S12.1 `CFD_Requirements::REQ_S12_1`: as REQ-S07's row; satisfied by defineTheRoom; verified by VC-S12.1 `CFD_Verification::VC_S12_1_SharedInterpretation`; the pilot's waiting obligation OBL-S12.1-1 `CFD_Requirements::OBL_S12_1_1` (case VC-S12.1-1) now derived from it<br>`CFD_Interfaces::EdgeCoverage` |
| 76 | \| REQ-C01 \| | REQ-C01 `CFD_Requirements::REQ_C01`: as REQ-S07's row; satisfied by defineTheRoom; verified by VC-C01-I `CFD_Verification::VC_C01_OneSource`<br>`CFD_Interfaces::Configuration::everyParameterFromIt` |
| 77 | \| REQ-C02 \| | REQ-C02 `CFD_Requirements::REQ_C02`: as REQ-S07's row; satisfied by defineTheRoom; verified by VC-C02 `CFD_Verification::VC_C02_ValidatedAtLoad`<br>`CFD_Interfaces::Configuration::validatedAtLoad`<br>the rationale's four cases since 2026-10-03: OBL-C02-3 `CFD_Requirements::OBL_C02_3` (case VC-C02-3) and OBL-C02-2 `CFD_Requirements::OBL_C02_2` (case VC-C02-2) |
| 78 | \| REQ-C03 \| | REQ-C03 `CFD_Requirements::REQ_C03`: as REQ-S07's row; satisfied by defineTheRoom; verified by VC-C03 `CFD_Verification::VC_C03_ScenarioInheritance`, which names the two tests the row does<br>`CFD_Interfaces::Configuration::scenarioIsItsBaseWithItsChanges` |
| 79 | \| REQ-C04 \| | REQ-C04 `CFD_Requirements::REQ_C04`: as REQ-S07's row; satisfied by defineTheRoom; verified by VC-C04-I `CFD_Verification::VC_C04_ConstantsOnce`<br>`CFD_Interfaces::PhysicalConstants::definedOnce` |

## 3.2 Cascade rules

| Lines | Opens | Destination |
|---|---|---|
| 191 | \| config.py \| boundary_concentration, boundary_registry, | generated view: `System-model/generated/DSM.md` (the connections, the cascade and the import tables), from `CFD_Architecture::CleanRoomSimulation::configToMesh`, `CFD_Architecture::CleanRoomSimulation::configToStaggered`, `CFD_Architecture::CleanRoomSimulation::configToRegistry`, `CFD_Architecture::CleanRoomSimulation::configToFlowSolver`, `CFD_Architecture::CleanRoomSimulation::configToScenarios` and the pilot's `configTo` interfaces; boundary_staggered, boundary_vents, momentum, pressure and turbulence are pending modules and listed in DSM.md's crossing imports; scripts/visual_frames.py is not a part of the system (it reads a run file's recorded mapping) |
| 191 | New/changed/removed config fields are handled by all consumers | OBL-C01-2 `CFD_Requirements::OBL_C01_2` (case VC-C01-2) |
| 191 | The optional transport block (SimConfig.transport, a TransportSpec | `CFD_Interfaces::TransportSettings`<br>OBL-C02-8 `CFD_Requirements::OBL_C02_8` (case VC-C02-8)<br>docstring: `src/config.py`, `TransportSpec`, `SimConfig._parse_transport`<br>the eddy viscosity refused without turbulent_schmidt: REQ-T13 `CFD_Requirements::REQ_T13` with VC-T13 `CFD_Verification::VC_T13_TurbulentDiffusivity` |
| 191 | the optional turbulence block (SimConfig.turbulence, a TurbulenceSpec | `CFD_Interfaces::TurbulenceSettings`<br>OBL-C02-9 `CFD_Requirements::OBL_C02_9` (case VC-C02-9)<br>docstring: `src/config.py`, `TurbulenceSpec`, `SimConfig._parse_turbulence`<br>its readers (turbulence, the coupled solve): the flow solver's slice (ADR-019 G) |
| 191 | the segment keys (concentration, hepa_filtered, deposition_surface | OBL-C02-3 `CFD_Requirements::OBL_C02_3` (case VC-C02-3)<br>docstring: `src/config.py`, `BoundarySpec`<br>their reader: OBL-T10-1 `CFD_Requirements::OBL_T10_1` (case VC-T10-1), OBL-T09-1 `CFD_Requirements::OBL_T09_1` (case VC-T09-1) |
| 191 | output_interval becomes FieldHistory's interval | `CFD_Interfaces::RunControlSettings`<br>docstring: `src/solver_transport.py`, `FieldHistory` |
| 191 | pressure_rtol, max_pressure_iter and the optional pressure_preconditioner | `CFD_Interfaces::FlowSolveSettings`<br>`CFD_Interfaces::RunControlSettings`<br>`CFD_Interfaces::ScenarioSettings`<br>OBL-C02-7 `CFD_Requirements::OBL_C02_7` (case VC-C02-7)<br>OBL-C02-1 `CFD_Requirements::OBL_C02_1` (case VC-C02-1) (pressure_tol refused)<br>docstring: `src/config.py`, `SimConfig` (Attributes and Notes, added in this slice), `SimConfig.merged_mapping`<br>their readers (pressure, momentum, solver_staggered, time_integration): the flow solver's and the scenarios' slices (ADR-019 G) |
| 191 | SOLVER_KEYS is the one ordered list of solver keys | OBL-C01-1 `CFD_Requirements::OBL_C01_1` (case VC-C01-1)<br>the code: `src/config.py`, `SOLVER_KEYS` with the comment above it |
| 191 | CFL_NUMBER_BOUND, PRESSURE_RTOL_BOUNDS, PRESSURE_PRECONDITIONERS | OBL-C01-3 `CFD_Requirements::OBL_C01_3` (case VC-C01-3)<br>`CFD_Interfaces::Configuration::everyParameterFromIt`<br>the code: `src/config.py`, `CFL_NUMBER_BOUND`, `PRESSURE_RTOL_BOUNDS`, `PRESSURE_PRECONDITIONERS`, `PRESSURE_JACOBI`, `MULTIGRID`, `ADVECTION_SCHEMES`, `DEPOSITION_SURFACES` |
| 191 | The boundary type `fixed_flow_outlet` (ECR-002 step 3 | OBL-C02-4 `CFD_Requirements::OBL_C02_4` (case VC-C02-4)<br>OBL-S12.1-3 `CFD_Requirements::OBL_S12_1_3` (case VC-S12.1-3)<br>`CFD_Interfaces::EdgeCoverage::prescribedVelocity`<br>docstring: `src/config.py`, `SimConfig._check_fixed_flow_outlets`, `BoundarySpec` (the blank and the pressure outlet's velocity, added in this slice)<br>the velocity layer's resolved velocities: the boundaries' slice (ADR-019 G) |
| 191 | The scenario section (ADR-014 B, step 1): SimConfig.scenario | `CFD_Interfaces::ScenarioSettings`<br>OBL-C03-2 `CFD_Requirements::OBL_C03_2` (case VC-C03-2)<br>OBL-C03-1 `CFD_Requirements::OBL_C03_1` (case VC-C03-1)<br>docstring: `src/config.py`, `ScenarioSpec`, `ScenarioSpec.times`, `ScenarioSpec.active`, `ScenarioSpec.mapping`, `Replace`, `merge_mappings`<br>its reader (scenarios): the scenarios slice (ADR-019 G) |
| 191 | The placement section (ADR-015 D, step 4): SimConfig.placement | `CFD_Interfaces::PlacementSettings`<br>OBL-C01-3 `CFD_Requirements::OBL_C01_3` (case VC-C01-3) (MOUNT_SURFACES, PLACEMENT_RULES, WORST_CASE and MEAN imported)<br>docstring: `src/config.py`, `PlacementSpec`<br>FLOW_FREE_SECTIONS: docstring: `src/time_integration.py`, `flow_inputs`<br>RESTART_EXCLUDED_SECTIONS: REQ-T21 `CFD_Requirements::REQ_T21` (case VC-D14-7)<br>its reader (placement): the alert monitor and placement slice (ADR-019 G) |
| 191 | solver.backend (prompt 96, ADR-017 E): `reference`, the default | OBL-C02-14 `CFD_Requirements::OBL_C02_14` (case VC-C02-14)<br>`CFD_Interfaces::FlowSolveSettings`<br>docstring: `src/config.py`, `SimConfig.check_backend`, `SimConfig.with_backend`, `check_core_module`<br>the code: `src/config.py`, `BACKENDS`, `COMPILED_BACKENDS`, `DEFAULT_BACKEND` with the comment above them<br>its readers (core_backend, the restart hash, flow_inputs) and the device stages: the compiled core's slice (ADR-019 G); until it lands docs/SYSTEM.md keeps the text |
| 192 | \| constants.py \| particles \| Constant names and SI values unchanged | generated view: `System-model/generated/DSM.md`, from `CFD_Architecture::CleanRoomSimulation::constantsToParticles`<br>OBL-C04-1 `CFD_Requirements::OBL_C04_1` (case VC-C04-1)<br>`CFD_Interfaces::PhysicalConstants::definedOnce`<br>docstring: `src/constants.py`, the module's |
| 193 | \| mesh.py \| boundary_staggered, momentum, pressure, | generated view: `System-model/generated/DSM.md`, from `CFD_Architecture::CleanRoomSimulation::gridToStaggered`, `CFD_Architecture::CleanRoomSimulation::gridToFlowSolver`, `CFD_Architecture::CleanRoomSimulation::gridToScenarios` and the pilot's `gridTo` interfaces; boundary_staggered, momentum, pressure and turbulence are pending modules; scripts/visual_frames.py is not a part |
| 193 | Grid dimensions, cell arrays, and coordinate arrays are consumed correctly | `CFD_Interfaces::Grid` (its members and their array items `CFD_Interfaces::XFaceLengths`, `CFD_Interfaces::YFaceLengths`, `CFD_Interfaces::XCellLengths`, `CFD_Interfaces::YCellLengths`, `CFD_Interfaces::CellClassification`) |
| 193 | Centers stay face midpoints; staggered averaging depends on it. | `CFD_Interfaces::Grid::centresAreFaceMidpoints`<br>`CFD_Interfaces::StaggeredLayout::centreAverage`<br>OBL-S11-1 `CFD_Requirements::OBL_S11_1` (case VC-S11-1)<br>OBL-S07-2 `CFD_Requirements::OBL_S07_2` (case VC-S07-2) |
| 193 | solver_transport and turbulence read dx_face and dy_face | `CFD_Interfaces::Grid` (dx_face, dy_face, cell_type and the face and node coordinates)<br>docstring: `src/mesh.py`, the module's, `Mesh`<br>the readers named: solver_transport through `CFD_Architecture::CleanRoomSimulation::gridToTransport`, scalar_scheme through `CFD_Architecture::CleanRoomSimulation::gridToScheme`; turbulence is a pending module, the flow solver's slice (ADR-019 G) |
| 193 | obstacle_mask is the one rule that puts an obstacle on the mesh | OBL-S12.1-6 `CFD_Requirements::OBL_S12_1_6` (case VC-S12.1-6)<br>`CFD_Interfaces::Grid::obstacleRule`<br>docstring: `src/mesh.py`, `Mesh.obstacle_mask` |
| 193 | Since ADR-014 step 6b: an axis with breakpoints takes the loader's faces | OBL-S11-2 `CFD_Requirements::OBL_S11_2` (case VC-S11-2)<br>`CFD_Interfaces::Grid::stretchingPerAxis` |
| 194 | \| staggered.py \| solver_staggered, boundary_staggered, | generated view: `System-model/generated/DSM.md`, from `CFD_Architecture::CleanRoomSimulation::layoutToBoundary`, `CFD_Architecture::CleanRoomSimulation::layoutToTransport`, `CFD_Architecture::CleanRoomSimulation::layoutToMarch` and `CFD_Architecture::CleanRoomSimulation::layoutToFlowSolver`; boundary_staggered, boundary_vents, momentum, pressure and turbulence are pending modules; the tests are not parts; the compiled core's binding (a drift's `u` and `v`): the compiled core's slice (ADR-019 G); until it lands docs/SYSTEM.md keeps the text |
| 194 | Face array shapes and the face-to-center averaging contract unchanged. | OBL-S07-1 `CFD_Requirements::OBL_S07_1` (case VC-S07-1)<br>OBL-S07-2 `CFD_Requirements::OBL_S07_2` (case VC-S07-2)<br>`CFD_Interfaces::StaggeredLayout` |
| 194 | FaceVelocities (ADR-011 A, REQ-S13) is the transport solver's | OBL-S13-1 `CFD_Requirements::OBL_S13_1` (case VC-S13-1)<br>`CFD_Interfaces::FaceVelocities` (it specializes `CFD_Interfaces::StaggeredLayout`), `CFD_Interfaces::FaceVelocities::readOnlyCopies`<br>docstring: `src/staggered.py`, the module's, `FaceVelocities` |
| 194 | edge_cells and edge_cell_inputs are where both boundary layers read | OBL-S12.1-4 `CFD_Requirements::OBL_S12_1_4` (case VC-S12.1-4), which names tests/test_staggered.py::TestEdgeCells<br>`CFD_Interfaces::EdgeCellInputs`<br>`CFD_Interfaces::LayoutPort` |
| 194 | obstacle_face_inputs is the same for the equipment vents | OBL-S12.1-4 `CFD_Requirements::OBL_S12_1_4` (case VC-S12.1-4)<br>`CFD_Interfaces::EdgeCellInputs` (its documentation)<br>docstring: `src/staggered.py`, `obstacle_face_inputs`<br>boundary_vents.vent_runs: the boundaries' slice (ADR-019 G) |
| 195 | \| boundary_registry.py \| boundary_staggered, boundary_concentration, | generated view: `System-model/generated/DSM.md`, from `CFD_Architecture::CleanRoomSimulation::coverageToBoundary` and `CFD_Architecture::CleanRoomSimulation::scenariosBuildTheRegistry`; boundary_staggered, boundary_vents and turbulence are pending modules |
| 195 | Coverage rule (same edge, inclusive range, first match | OBL-S12.1-2 `CFD_Requirements::OBL_S12_1_2` (case VC-S12.1-2)<br>OBL-S12.1-3 `CFD_Requirements::OBL_S12_1_3` (case VC-S12.1-3)<br>`CFD_Interfaces::EdgeCoverage::firstCoveringSegment`, `CFD_Interfaces::EdgeCoverage::wallWhereUncovered`, `CFD_Interfaces::EdgeCoverage::wallBehindSolid`, `CFD_Interfaces::EdgeCoverage::prescribedVelocity` |
| 195 | A fixed_flow_outlet carries its stated velocity outward | OBL-S12.1-3 `CFD_Requirements::OBL_S12_1_3` (case VC-S12.1-3)<br>docstring: `src/boundary_registry.py`, `EdgeCondition`, `condition_of`, `fixed_flow_condition` |
| 195 | coverage_along is the one derivation of which faces a segment covers | OBL-S12.1-2 `CFD_Requirements::OBL_S12_1_2` (case VC-S12.1-2)<br>OBL-S12.1-4 `CFD_Requirements::OBL_S12_1_4` (case VC-S12.1-4)<br>OBL-S12.1-1 `CFD_Requirements::OBL_S12_1_1` (case VC-S12.1-1), which names the agreement test<br>docstring: `src/boundary_registry.py`, `BoundaryRegistry.coverage_along` |
| 195 | coverage_on is the vents' counterpart (ADR-014 J) | OBL-S12.1-5 `CFD_Requirements::OBL_S12_1_5` (case VC-S12.1-5)<br>`CFD_Interfaces::EdgeCoverage::ventsOnTheirRoomEdge`<br>docstring: `src/boundary_registry.py`, `BoundaryRegistry.coverage_on`<br>the code: `src/boundary_registry.py`, `ROOM_EDGE_OF_FACE` with the comment above it |

## 3.3 Cross-cutting concerns

| Lines | Opens | Destination |
|---|---|---|
| 220 | These concerns span multiple modules. | `CFD_Interfaces::FieldArray` (its documentation: every array item specializes it, the foundation's new arrays included) |
| 222 | **Array conventions:** | `CFD_Interfaces::CellField` and `CFD_Interfaces::FieldArray`, as in the pilot's ledger<br>`CFD_Interfaces::StaggeredLayout::float64RowMajor` (the face arrays too) |
| 224 | **Unit system:** | `CFD_Interfaces::FieldArray::siUnits`<br>`CFD_Interfaces::Configuration::siUnits` (every value of the configuration) |
| 226 | **Coordinate system:** | `CFD_Interfaces::FieldArray::coordinateSystem`<br>`CFD_Interfaces::Grid` (x[0] and y[0] at 0, the origin bottom-left)<br>`CFD_Interfaces::PhysicalConstants` (gravity in -y) |

## 3.4 Components (generated)

| Lines | Opens | Destination |
|---|---|---|
| 236 | \| `src/boundary_registry.py` \| | generated view: section 3.4 of docs/SYSTEM.md, from the module's docstring by `scripts/gen_system_map.py`; `CFD_Architecture::BoundaryRegistry` (its documentation) |
| 239 | \| `src/config.py` \| | generated view, as above; `CFD_Architecture::ConfigurationLoader` (its documentation) |
| 240 | \| `src/constants.py` \| | generated view, as above; `CFD_Architecture::PhysicalConstants` (its documentation) |
| 247 | \| `src/mesh.py` \| | generated view, as above; `CFD_Architecture::MeshBuilder` (its documentation) |
| 259 | \| `src/staggered.py` \| | generated view, as above; `CFD_Architecture::FieldLayout` (its documentation) |

## 4 config.py

| Lines | Opens | Destination |
|---|---|---|
| 302 | ### config.py --> all modules | generated view: `System-model/generated/DSM.md` (the connections and the cascade), from the `configTo` interfaces of `CFD_Architecture::CleanRoomSimulation`, `CFD_Architecture::CleanRoomSimulation::configToMesh` among them<br>`CFD_Architecture::ConfigurationLoader`<br>`CFD_Interfaces::ConfigurationPort` |
| 305 to 308 | SimConfig: SimConfig(yaml_path) | docstring: `src/config.py`, `SimConfig`, `SimConfig.from_dict`<br>OBL-C02-2 `CFD_Requirements::OBL_C02_2` (case VC-C02-2) (from_dict validates as the file constructor) |
| 309 to 311 | merged_mapping() -> dict | OBL-C01-4 `CFD_Requirements::OBL_C01_4` (case VC-C01-4)<br>`CFD_Interfaces::Configuration::recordsWhatItLoaded`<br>docstring: `src/config.py`, `SimConfig.merged_mapping` |
| 312 to 313 | room_width, room_height: float (meters) | `CFD_Interfaces::RoomSettings`<br>docstring: `src/config.py`, `SimConfig` (Attributes, added in this slice) |
| 314 to 319 | transient: TransientSpec \| None | `CFD_Interfaces::FlowSolveSettings`<br>OBL-C02-10 `CFD_Requirements::OBL_C02_10` (case VC-C02-10)<br>docstring: `src/config.py`, `TransientSpec`, `ForceSpec`, `SimConfig._parse_transient`<br>the code: `src/config.py`, `TRANSIENT_SCHEMES`, `STEP_COUNT_ROUNDING` with the comment above them<br>tier 2's reader: the scenarios slice (ADR-019 G) |
| 320 to 328 | stretch_x, stretch_y: StretchSpec | `CFD_Interfaces::RoomSettings`<br>OBL-C02-6 `CFD_Requirements::OBL_C02_6` (case VC-C02-6)<br>`CFD_Interfaces::Grid::stretchingPerAxis`<br>docstring: `src/config.py`, `StretchSpec`, `Breakpoint`, `breakpoint_faces`, `SimConfig._parse_stretch`, `SimConfig._parse_breakpoints`<br>the code: `src/config.py`, `MAX_GROWTH_RATIO` with the comment above it |
| 329 to 335 | rho, mu: float (SI) | `CFD_Interfaces::FluidAndParticleSettings`<br>`CFD_Interfaces::PhysicalConstants` (the reference air properties are these keys)<br>docstring: `src/config.py`, `SimConfig` (Attributes, added in this slice), `HepaReference` |
| 336 to 337 | dt, t_end: float (seconds) | `CFD_Interfaces::RunControlSettings`<br>docstring: `src/config.py`, `SimConfig` (Attributes, added in this slice) |
| 338 to 341 | convergence_tol: float | `CFD_Interfaces::FlowSolveSettings`<br>OBL-C02-7 `CFD_Requirements::OBL_C02_7` (case VC-C02-7)<br>docstring: `src/config.py`, `SimConfig` (Attributes, added in this slice), `SimConfig._require_relaxation_factor` |
| 342 to 344 | max_pressure_iter: int # the CG iteration cap | `CFD_Interfaces::FlowSolveSettings`<br>OBL-C02-7 `CFD_Requirements::OBL_C02_7` (case VC-C02-7)<br>docstring: `src/config.py`, `SimConfig` (Attributes, added in this slice)<br>the code: `src/config.py`, `PRESSURE_RTOL_BOUNDS` with the comment above it; the committed values are configs/'s, pinned by tests/test_config.py::TestPressureKeys::test_every_committed_configuration_names_the_new_key_and_cap |
| 345 to 346 | momentum_sweeps: int # optional | OBL-C02-7 `CFD_Requirements::OBL_C02_7` (case VC-C02-7)<br>the code: `src/config.py`, `DEFAULT_MOMENTUM_SWEEPS` with the comment above it |
| 347 to 349 | stopping_rule: str # optional | OBL-C02-7 `CFD_Requirements::OBL_C02_7` (case VC-C02-7)<br>the code: `src/config.py`, `STOPPING_RULES`, `DEFAULT_ITERATION_ERROR_TOL`, `DEFAULT_MASS_IMBALANCE_TOL` with the comments above them |
| 350 to 354 | pressure_preconditioner: str # optional | OBL-C02-7 `CFD_Requirements::OBL_C02_7` (case VC-C02-7)<br>the code: `src/config.py`, `PRESSURE_PRECONDITIONERS`, `DEFAULT_PRESSURE_PRECONDITIONER` with the comment above them |
| 355 to 358 | checkpoint_interval: int \| None | `CFD_Interfaces::RunControlSettings`<br>OBL-C02-7 `CFD_Requirements::OBL_C02_7` (case VC-C02-7)<br>docstring: `src/config.py`, `SimConfig` (Attributes, added in this slice), `ScenarioSpec` (Notes) |
| 359 to 362 | # SOLVER_KEYS is the one ordered tuple of the fifteen keys above | OBL-C01-1 `CFD_Requirements::OBL_C01_1` (case VC-C01-1)<br>OBL-C02-1 `CFD_Requirements::OBL_C02_1` (case VC-C02-1)<br>docstring: `src/config.py`, `SimConfig` (Notes, added in this slice)<br>the code: `src/config.py`, `SOLVER_KEYS` (sixteen keys since solver.backend, prompt 96: the text's "fifteen" is stale), `RETIRED_PRESSURE_TOL_KEY` |
| 363 to 376 | transport: TransportSpec \| None | `CFD_Interfaces::TransportSettings`<br>OBL-C02-8 `CFD_Requirements::OBL_C02_8` (case VC-C02-8)<br>docstring: `src/config.py`, `TransportSpec`, `SimConfig._parse_transport`<br>the code: `src/config.py`, `CFL_NUMBER_BOUND`, `ADVECTION_SCHEMES` with the comment above them |
| 377 to 394 | turbulence: TurbulenceSpec \| None | `CFD_Interfaces::TurbulenceSettings`<br>OBL-C02-9 `CFD_Requirements::OBL_C02_9` (case VC-C02-9)<br>docstring: `src/config.py`, `TurbulenceSpec`, `SimConfig._parse_turbulence`, `SimConfig._inlet_turbulence`<br>the model constants and the coupled solve: the flow solver's slice (ADR-019 G) |
| 395 to 396 | boundaries: dict[str, BoundarySpec] | `CFD_Interfaces::RoomSettings`<br>docstring: `src/config.py`, `SimConfig` (Attributes, added in this slice), `BoundarySpec`, `ObstacleSpec` |
| 397 to 401 | scenario: ScenarioSpec \| None | `CFD_Interfaces::ScenarioSettings`<br>OBL-C03-1 `CFD_Requirements::OBL_C03_1` (case VC-C03-1)<br>`CFD_Interfaces::Configuration::scenarioIsItsBaseWithItsChanges`<br>docstring: `src/config.py`, `ScenarioSpec`, `merge_mappings`, `SimConfig._merged_base` |
| 402 to 405 | ScenarioSpec: base_path, base (the merged base, read-only) | docstring: `src/config.py`, `ScenarioSpec` (hold_time's start, added in this slice), `ScenarioSpec.time_tolerance`<br>OBL-C02-11 `CFD_Requirements::OBL_C02_11` (case VC-C02-11) |
| 406 to 410 | times() -> tuple[float, ...] | OBL-C03-2 `CFD_Requirements::OBL_C03_2` (case VC-C03-2)<br>docstring: `src/config.py`, `ScenarioSpec.times`, `ScenarioSpec.active`, `ScenarioSpec.is_active`, `ScenarioSpec.mapping`, `ScenarioSpec` (Notes: checkpoint_interval)<br>the code: `src/config.py`, `EVENT_TIME_RTOL` with the comment above it |
| 411 to 415 | EventSpec: name, start, duration (None for an initial) | `CFD_Interfaces::ScenarioSettings`<br>OBL-C02-11 `CFD_Requirements::OBL_C02_11` (case VC-C02-11)<br>docstring: `src/config.py`, `EventSpec`, `EventSpec.end`, `EventSpec.segment`, `Replace`, `Set`, `Source`, `Initial`<br>the scenario manager's reading of them: the scenarios slice (ADR-019 G) |
| 416 to 418 | class_thresholds() -> tuple[float, ...] | `CFD_Interfaces::MonitoringSettings`<br>docstring: `src/config.py`, `SimConfig.class_thresholds`, `SimConfig.channel_classes`<br>the monitor's reading: the alert monitor and placement slice (ADR-019 G) |
| 419 to 421 | channel_classes(sizes) -> tuple[tuple[int, ...], ...] | `CFD_Interfaces::MonitoringSettings`<br>docstring: `src/config.py`, `channel_classes`<br>the readers that add them in this order: the alert monitor and placement slice (ADR-019 G); until it lands docs/SYSTEM.md keeps the text |
| 422 | # scenario.hold_time's start check reads the initial levels' channel sums | OBL-C02-11 `CFD_Requirements::OBL_C02_11` (case VC-C02-11)<br>docstring: `src/config.py`, `ScenarioSpec` (hold_time, added in this slice) |
| 423 to 427 | # refused at load (ValueError, TypeError for a wrong type): every rule of ADR-014 B | OBL-C02-11 `CFD_Requirements::OBL_C02_11` (case VC-C02-11)<br>docstring: `src/config.py`, `SimConfig._parse_scenario`, `SimConfig._check_intervals`, `Source` (a box with no non-SOLID cell centre refused by the manager) |
| 428 to 430 | # ADR-014 J, the equipment vents (step 0b, built 2026-10-16) | `CFD_Interfaces::RoomSettings`<br>OBL-C02-5 `CFD_Requirements::OBL_C02_5` (case VC-C02-5)<br>docstring: `src/config.py`, `BoundarySpec`, `SimConfig._vent_keys`<br>archive only (when it was built): ADR-014 J; the text itself is docs/SYSTEM.md at 80d225f until the document is archived |
| 431 to 432 | sensors: list[SensorSpec] # ValueError for a name a sensor before it has | `CFD_Interfaces::MonitoringSettings`<br>OBL-C02-2 `CFD_Requirements::OBL_C02_2` (case VC-C02-2)<br>docstring: `src/config.py`, `SensorSpec`, `SimConfig` (Attributes: each of its own name, added in this slice) |
| 433 to 441 | thresholds: dict[str, float] | `CFD_Interfaces::MonitoringSettings`<br>OBL-C02-12 `CFD_Requirements::OBL_C02_12` (case VC-C02-12)<br>docstring: `src/config.py`, `SimConfig._iso_thresholds`, `SimConfig` (Attributes, added in this slice) |
| 442 | iso_class: float \| None | `CFD_Interfaces::MonitoringSettings`<br>docstring: `src/config.py`, `SimConfig` (Attributes, added in this slice) |
| 443 to 444 | ISO_CLASS_KEY, ISO_CLASS_RANGE, ISO_REFERENCE_DIAMETER | the code: `src/config.py`, `ISO_CLASS_KEY`, `ISO_CLASS_RANGE`, `ISO_REFERENCE_DIAMETER`, `ISO_EXPONENT`, `ISO_SIGNIFICANT_FIGURES` with the comment above them |
| 445 to 459 | placement: PlacementSpec \| None # ADR-015 D, step 4 | `CFD_Interfaces::PlacementSettings`<br>OBL-C02-13 `CFD_Requirements::OBL_C02_13` (case VC-C02-13)<br>docstring: `src/config.py`, `PlacementSpec`, `SimConfig._parse_placement`, `SimConfig._stand_height`<br>the code: `src/config.py`, `MOUNT_SURFACES`, `PLACEMENT_RULES`, `WORST_CASE`, `MEAN` with the comment above them |
| 459 to 463 | The product file and its three layout copies state walls, ceiling | ADR-015 (its header: Alex's decisions of 2026-11-07 and 2026-11-08)<br>the code: `configs/clean_room_default.yaml`, its placement section, pinned by tests/test_config.py::TestPlacementSection::test_the_product_file_states_its_placement |
| 467 to 474 | BoundarySpec: type: str | `CFD_Interfaces::RoomSettings`<br>`CFD_Interfaces::EdgeCoverage` (the type and the prescribed velocity it gives)<br>docstring: `src/config.py`, `BoundarySpec` |
| 475 to 478 | # ADR-011 E; each validated at load, allowed on one segment type only | OBL-C02-3 `CFD_Requirements::OBL_C02_3` (case VC-C02-3)<br>docstring: `src/config.py`, `BoundarySpec` |
| 479 to 481 | # ADR-012 C and I (ECR-002 step 6); keyword-only | OBL-C02-9 `CFD_Requirements::OBL_C02_9` (case VC-C02-9)<br>docstring: `src/config.py`, `BoundarySpec` |
| 482 to 485 | # ADR-014 J (step 0b) and prompt 61's amendment | OBL-C02-5 `CFD_Requirements::OBL_C02_5` (case VC-C02-5)<br>docstring: `src/config.py`, `BoundarySpec` |
| 488 to 502 | A vent (`location: obstacle`, ADR-014 J) is a `velocity_inlet` | OBL-C02-5 `CFD_Requirements::OBL_C02_5` (case VC-C02-5)<br>docstring: `src/config.py`, `SimConfig._vent_keys`, `SimConfig._check_vents`, `SimConfig._check_recirculation`, `SimConfig._reject_overlapping_segments`<br>the same on the mesh's covered faces (boundary_vents.vent_runs): the boundaries' slice (ADR-019 G) |
| 502 to 504 | An inlet vent states its turbulence keys with the section present | OBL-C02-9 `CFD_Requirements::OBL_C02_9` (case VC-C02-9)<br>docstring: `src/config.py`, `SimConfig._check_vents` (the extent covering a face is checked when the boundary is built)<br>the boundary's check: the boundaries' slice (ADR-019 G) |
| 506 to 511 | `turbulence_intensity` and `dissipation_length` are required | OBL-C02-9 `CFD_Requirements::OBL_C02_9` (case VC-C02-9)<br>docstring: `src/config.py`, `SimConfig._inlet_turbulence` |
| 513 to 521 | A `fixed_flow_outlet` (ECR-002 step 3, ADR-012 D as amended | OBL-C02-4 `CFD_Requirements::OBL_C02_4` (case VC-C02-4)<br>OBL-S12.1-3 `CFD_Requirements::OBL_S12_1_3` (case VC-S12.1-3) (outward normal, zero tangential)<br>docstring: `src/config.py`, `SimConfig._check_fixed_flow_outlets`, `BoundarySpec`<br>a remainder not positive on the mesh: the boundaries' slice (ADR-019 G) |
| 522 to 526 | Since step 0b (ADR-014 J) a file with no pressure_outlet | OBL-C02-4 `CFD_Requirements::OBL_C02_4` (case VC-C02-4)<br>the code: `src/config.py`, `BALANCE_TOLERANCE`, `MESH_BALANCE_TOLERANCE` with the comments above them<br>the boundary's balance on the mesh's faces: the boundaries' slice (ADR-019 G) |
| 527 to 532 | Three further refusals at load (Alex, 2026-10-08, prompt 42b) | OBL-C02-4 `CFD_Requirements::OBL_C02_4` (case VC-C02-4)<br>docstring: `src/config.py`, `SimConfig._check_fixed_flow_outlets` (no velocity inlet), `BoundarySpec` (the pressure outlet's velocity and the blank velocity, added in this slice) |
| 534 to 543 | A `concentration` or `hepa_filtered` key on a segment | OBL-C02-3 `CFD_Requirements::OBL_C02_3` (case VC-C02-3)<br>docstring: `src/config.py`, `BoundarySpec`, `SimConfig._require_segment_type`, `SimConfig._reject_overlapping_segments` |
| 545 to 551 | `u_velocity` and `v_velocity` are optional | OBL-S12.1-3 `CFD_Requirements::OBL_S12_1_3` (case VC-S12.1-3)<br>`CFD_Interfaces::EdgeCoverage::prescribedVelocity`<br>docstring: `src/config.py`, `BoundarySpec`<br>docstring: `src/boundary_registry.py`, `condition_of` |

## 4 mesh.py

| Lines | Opens | Destination |
|---|---|---|
| 553 | ### mesh.py --> staggered, boundary_staggered, momentum, | generated view: `System-model/generated/DSM.md`, from `CFD_Architecture::CleanRoomSimulation::gridToStaggered` and the other `gridTo` interfaces<br>`CFD_Architecture::MeshBuilder`<br>`CFD_Interfaces::GridPort` |
| 556 to 558 | Mesh: x, y: ndarray (face coordinates, x[0] = 0 and x[nx] = width exactly) | `CFD_Interfaces::Grid` (x, y, xc, yc)<br>`CFD_Interfaces::Grid::extentExactAtTheLastFace`<br>`CFD_Interfaces::Grid::centresAreFaceMidpoints`<br>OBL-S11-1 `CFD_Requirements::OBL_S11_1` (case VC-S11-1)<br>docstring: `src/mesh.py`, the module's, `Mesh` |
| 559 to 562 | dx, dy: float (uniform spacing L / n | `CFD_Interfaces::Grid` (dx, dy, dx_cell, dy_cell, dx_face, dy_face)<br>OBL-S11-1 `CFD_Requirements::OBL_S11_1` (case VC-S11-1)<br>docstring: `src/mesh.py`, `Mesh` |
| 563 to 568 | stretch_ratio_x, stretch_ratio_y: float | `CFD_Interfaces::Grid` (stretch_ratio_x, stretch_ratio_y, min_spacing_x, min_spacing_y, is_uniform)<br>OBL-S11-2 `CFD_Requirements::OBL_S11_2` (case VC-S11-2)<br>docstring: `src/mesh.py`, `Mesh` |
| 569 to 572 | cell_type: ndarray[ny, nx] (FLUID=0, SOLID=1, BOUNDARY=2) | `CFD_Interfaces::Grid` (cell_type), `CFD_Interfaces::CellClassification`<br>`CFD_Interfaces::Grid::obstacleRule`<br>`CFD_Interfaces::Grid::boundaryRing`<br>OBL-S12.1-6 `CFD_Requirements::OBL_S12_1_6` (case VC-S12.1-6)<br>the code: `src/mesh.py`, `FLUID`, `SOLID`, `BOUNDARY`, `OBSTACLE_EDGE_TOLERANCE` with the comment above it |
| 573 to 575 | obstacle_mask(obstacle: ObstacleSpec) -> ndarray[ny, nx] bool | OBL-S12.1-6 `CFD_Requirements::OBL_S12_1_6` (case VC-S12.1-6)<br>docstring: `src/mesh.py`, `Mesh.obstacle_mask` |
| 576 to 577 | is_fluid(i: int, j: int) -> bool | docstring: `src/mesh.py`, `Mesh.is_fluid`, `Mesh.get_neighbors` |

## 4 staggered.py

| Lines | Opens | Destination |
|---|---|---|
| 580 | ### staggered.py --> boundary_concentration, boundary_staggered, | generated view: `System-model/generated/DSM.md`, from the `layoutTo` interfaces of `CFD_Architecture::CleanRoomSimulation`; the tests are not parts |
| 582 to 584 | Internal to the solver (REQ-S07), except FaceVelocities | `CFD_Architecture::FieldLayout` (its documentation)<br>`CFD_Interfaces::LayoutPort` (the layout and the edge-cell inputs it hands every reader)<br>`CFD_Interfaces::FaceVelocities`<br>docstring: `src/staggered.py`, the module's |
| 585 to 586 | Layout: u on vertical faces [ny, nx+1] | `CFD_Interfaces::StaggeredLayout`<br>REQ-S07 `CFD_Requirements::REQ_S07` |
| 589 to 590 | u_shape(mesh), v_shape(mesh), p_shape(mesh) -> tuple[int, int] | OBL-S07-1 `CFD_Requirements::OBL_S07_1` (case VC-S07-1)<br>`CFD_Interfaces::StaggeredLayout::float64RowMajor`<br>docstring: `src/staggered.py`, `u_shape`, `v_shape`, `p_shape`, `allocate_fields` |
| 591 to 592 | u_face_coordinates(mesh), v_face_coordinates(mesh), | `CFD_Interfaces::StaggeredLayout` (where u and v sit)<br>docstring: `src/staggered.py`, `u_face_coordinates`, `v_face_coordinates`, `cell_center_coordinates` |
| 593 | to_cell_centers(u, v) -> (u_c, v_c) each [ny, nx], plain two-face average | OBL-S07-2 `CFD_Requirements::OBL_S07_2` (case VC-S07-2)<br>`CFD_Interfaces::StaggeredLayout::centreAverage`<br>docstring: `src/staggered.py`, `to_cell_centers` |
| 594 | check_staggered_pair(u, v) -> None | OBL-S07-1 `CFD_Requirements::OBL_S07_1` (case VC-S07-1)<br>`CFD_Interfaces::StaggeredLayout::onePairOneMesh`<br>docstring: `src/staggered.py`, `check_staggered_pair` |
| 595 to 597 | edge_cells(cell_type, edge) -> ndarray | OBL-S12.1-4 `CFD_Requirements::OBL_S12_1_4` (case VC-S12.1-4)<br>`CFD_Interfaces::EdgeCellInputs`, `CFD_Interfaces::EdgeCellInputs::inFaceOrder`<br>docstring: `src/staggered.py`, `edge_cells`, `edge_cell_inputs` |
| 598 to 603 | obstacle_face_inputs(mesh, obstacle, face) -> ObstacleFace | OBL-S12.1-4 `CFD_Requirements::OBL_S12_1_4` (case VC-S12.1-4)<br>`CFD_Interfaces::EdgeCellInputs` (its documentation)<br>docstring: `src/staggered.py`, `obstacle_face_inputs`, `ObstacleFace`<br>the wall_mu layout of the corner faces: the flow solver's slice (ADR-019 G) |
| 604 to 607 | FaceVelocities: u [ny, nx+1], v [ny+1, nx] | OBL-S13-1 `CFD_Requirements::OBL_S13_1` (case VC-S13-1)<br>`CFD_Interfaces::FaceVelocities`, `CFD_Interfaces::FaceVelocities::readOnlyCopies`<br>docstring: `src/staggered.py`, `FaceVelocities` (frozen, compared and hashed by identity, added in this slice), `FaceVelocities.copy_of` |

## 4 boundary_registry.py

| Lines | Opens | Destination |
|---|---|---|
| 610 | ### boundary_registry.py --> boundary_staggered, boundary_concentration, | generated view: `System-model/generated/DSM.md`, from `CFD_Architecture::CleanRoomSimulation::coverageToBoundary` and `CFD_Architecture::CleanRoomSimulation::scenariosBuildTheRegistry`; boundary_staggered, boundary_vents and turbulence are pending modules |
| 612 to 614 | Configuration interpretation implemented once for every boundary imposition | `CFD_Architecture::BoundaryRegistry` (its documentation)<br>REQ-S12.1 `CFD_Requirements::REQ_S12_1`<br>`CFD_Interfaces::CoveragePort`<br>docstring: `src/boundary_registry.py`, the module's |
| 614 to 616 | The layers hand coverage_along the coordinates along an edge | OBL-S12.1-4 `CFD_Requirements::OBL_S12_1_4` (case VC-S12.1-4)<br>`CFD_Interfaces::EdgeCellInputs`<br>docstring: `src/boundary_registry.py`, the module's, `BoundaryRegistry.coverage_along` |
| 619 to 622 | EDGES = ("bottom", "top", "left", "right") | OBL-S12.1-5 `CFD_Requirements::OBL_S12_1_5` (case VC-S12.1-5)<br>`CFD_Interfaces::EdgeCoverage::ventsOnTheirRoomEdge`<br>the code: `src/boundary_registry.py`, `EDGES`, `ROOM_EDGE_OF_FACE` with the comment above it<br>archive only (where it was before): staggered.py until ADR-014 step 2; the text itself is docs/SYSTEM.md at 80d225f until the document is archived |
| 623 to 624 | EdgeCondition: bc_type, u_prescribed, v_prescribed # frozen | `CFD_Interfaces::EdgeCoverage` (conditionType, uPrescribed, vPrescribed, segment, solid), `CFD_Interfaces::EdgeCoverage::readOnly`<br>docstring: `src/boundary_registry.py`, `EdgeCondition`, `EdgeCoverage` (frozen, added in this slice)<br>the code: `src/boundary_registry.py`, `UNCOVERED`, `BEHIND_SOLID`, `NO_SLIP_WALL` |
| 625 | covers(spec, edge, coordinate) -> bool # same edge, inclusive range | OBL-S12.1-2 `CFD_Requirements::OBL_S12_1_2` (case VC-S12.1-2)<br>`CFD_Interfaces::EdgeCoverage::firstCoveringSegment`<br>docstring: `src/boundary_registry.py`, `covers` |
| 626 to 630 | condition_of(spec, edge) -> EdgeCondition | OBL-S12.1-3 `CFD_Requirements::OBL_S12_1_3` (case VC-S12.1-3)<br>`CFD_Interfaces::EdgeCoverage::prescribedVelocity`<br>docstring: `src/boundary_registry.py`, `condition_of`, `fixed_flow_condition` |
| 631 to 638 | BoundaryRegistry: __init__(config: SimConfig) | `CFD_Architecture::BoundaryRegistry`<br>`CFD_Architecture::CleanRoomSimulation::configToRegistry`<br>OBL-S12.1-2 `CFD_Requirements::OBL_S12_1_2` (case VC-S12.1-2)<br>docstring: `src/boundary_registry.py`, `BoundaryRegistry`, `BoundaryRegistry.boundaries`, `BoundaryRegistry.spec`, `BoundaryRegistry.segment_at`, `BoundaryRegistry.condition_at` |
| 639 to 642 | coverage_along(edge, coordinates, solid) -> list[EdgeCoverage] | OBL-S12.1-2 `CFD_Requirements::OBL_S12_1_2` (case VC-S12.1-2)<br>`CFD_Interfaces::EdgeCoverage::wallBehindSolid`<br>docstring: `src/boundary_registry.py`, `BoundaryRegistry.coverage_along` |
| 643 to 648 | vents() -> dict[str, BoundarySpec] # ADR-014 J | OBL-S12.1-5 `CFD_Requirements::OBL_S12_1_5` (case VC-S12.1-5)<br>docstring: `src/boundary_registry.py`, `BoundaryRegistry.vents`, `BoundaryRegistry.coverage_on`, `covers_face` |
| 649 | OBSTACLE = "obstacle" # config.OBSTACLE_LOCATION | OBL-C01-3 `CFD_Requirements::OBL_C01_3` (case VC-C01-3) (the name is the configuration's)<br>the code: `src/boundary_registry.py`, `OBSTACLE`; `src/config.py`, `OBSTACLE_LOCATION` |

## Docstrings that gained a contract in this slice

Each is a contract `docs/SYSTEM.md` states that the module's docstring did not. No statement of
code changed: each changed module's syntax tree, docstrings removed, is the same before and after
(the report says how it was compared).

| Module | Docstring | What it gained | From SYSTEM.md lines |
|---|---|---|---|
| `src/config.py` | `SimConfig` | an Attributes section: every attribute of the loaded configuration with its unit or its default, the sensors' names unique; and a Notes section: SOLVER_KEYS the one ordered list, any other key refused naming it, the retired pressure_tol refused naming pressure_rtol | 312 to 362, 395 to 397, 431 to 442 |
| `src/config.py` | `ScenarioSpec` | hold_time needs an initial event that starts some channel's sum at or above its threshold | 403 to 404, 422 |
| `src/config.py` | `BoundarySpec` | a fixed-flow outlet states none by leaving velocity out, a blank value refused; velocity refused on a pressure outlet | 527 to 532 |
| `src/staggered.py` | `FaceVelocities` | frozen, and compared and hashed by identity | 604 |
| `src/boundary_registry.py` | `EdgeCondition`, `EdgeCoverage` | frozen; UNCOVERED and BEHIND_SOLID the two values with no segment | 623 to 624 |
