# Migration slice 1: the foundation (design)

Strategy chat, 2026-12-17. The design prompt 116 builds to, under the charter as amended on
2026-12-14: this file holds the design elements; the builder applies them verbatim, transcribes
the contracts' detail from docs/SYSTEM.md section 4, keeps the bookkeeping (verification cases,
ledger, views) and reports anything in this design it finds wrong under "Model feedback".

## What the slice covers

The modules every other part reads before any field exists: the configuration, the physical
constants, the boundary registry, the mesh and the staggered layout. Their text in SYSTEM.md:
section 2.3 (REQ-C01 to C04), the rows of REQ-S07, REQ-S11 and REQ-S12.1 in section 2.1, the
rows of section 3.2 for the five modules, section 3.3's concerns that touch them, and section
4's blocks `config.py`, `mesh.py`, `staggered.py` and `boundary_registry.py`, and the
constants' definitions.

## Physical parts (CFD_Architecture)

| Usage | Definition | Module | Role | Function allocated |
|---|---|---|---|---|
| config | ConfigurationLoader | src/config.py | modelled (was external) | defineTheRoom |
| constants | PhysicalConstants | src/constants.py | modelled (new) | defineTheRoom |
| boundary_registry | BoundaryRegistry | src/boundary_registry.py | modelled (new) | defineTheRoom |
| mesh | MeshBuilder | src/mesh.py | modelled (was external) | representTheRoomOnAGrid |
| staggered | FieldLayout | src/staggered.py | modelled (new) | representTheRoomOnAGrid |

Each definition's doc says what the module does and what it never does, in two or three
sentences, from SYSTEM.md's section 3.2 row.

## Items (CFD_Interfaces), at ADR-019 B's level: shapes, dtypes, SI units, read-only, value constraints, never signatures

- **Configuration.** The validated, read-only parameter set of a run. Attributes grouped by the
  function that reads them, each group naming its keys' meaning, not its code: the room
  (domain, boundary segments, obstacles); the fluid and the particles (sizes, density, the HEPA
  reference, surface properties); the flow solve's settings (tolerances, caps, relaxation,
  stopping rule, preconditioner); the transport's settings; the turbulence model's settings;
  the scenario (base, events, end time); monitoring (sensors, thresholds, ISO class, channels);
  placement; run control (output and checkpoint intervals). Constraints: every simulation
  parameter comes from it (REQ-C01); every key is validated when it is loaded, each refusal
  naming the key (REQ-C02); a scenario's values are its base's with its own changes (REQ-C03).
- **PhysicalConstants.** Gravity, the Boltzmann constant and the reference air properties,
  each named with its SI unit, defined once (REQ-C04).
- **Grid** (exists; extend). Face coordinates per axis with the domain's extent exact at the last
  face; cell centres and widths; face-to-centre distances; per-axis stretching or breakpoints;
  the cell classification (FLUID, SOLID, BOUNDARY) with the obstacle rule (a cell is SOLID when
  its centre lies in an obstacle to within the stated tolerance of its width).
- **StaggeredLayout** (new). The arrangement of the fields on the grid: u on vertical faces
  [ny, nx+1], v on horizontal faces [ny+1, nx], pressure and every scalar at cell centres
  [ny, nx], float64, row-major contiguous. This item is the 2D design constraint REQ-S07 and
  says so in its doc; FaceVelocities (exists) specialises it.
- **EdgeCoverage** (new). For each face along a domain edge or an obstacle face: the segment that
  covers it (the first covering one in configuration order), its condition (type, prescribed
  normal and tangential velocity), a wall where none covers it, and a wall behind a SOLID cell.
  Read-only. The one derivation every boundary layer reads (REQ-S12.1).

## Ports and connections

New ports: ConstantsPort (constants out), LayoutPort (layout and the edge-cell inputs out),
CoveragePort (coverage out). Existing: ConfigurationPort, GridPort. The connection list is
derived from the import graph (gen_system_map), not chosen: every import between two parts the
model holds, where one is modelled, is an interface when an item of this design flows across
it, or a named dependency with a doc saying what the use is. The builder lists every
connection in the report. An import this design cannot explain is a finding for the strategy
chat, not something to model away.

## Requirements carried (verbatim from SYSTEM.md, status and dated history kept)

| ID | Kind | Satisfied by |
|---|---|---|
| REQ-C01 | capability | defineTheRoom |
| REQ-C02 | capability | defineTheRoom |
| REQ-C03 | capability | defineTheRoom |
| REQ-C04 | capability | defineTheRoom |
| REQ-S12.1 | capability | defineTheRoom |
| REQ-S11 | designConstraint | mesh |
| REQ-S07 | designConstraint | staggered (solver_staggered joins when the flow slice lands) |

Obligations: the "what to check" text of section 3.2's rows for the five modules and section
4's statements of what holds at each boundary, as obligations under their parent, each with a
verification case naming the tests SYSTEM.md names. The waiting obligation under REQ-S12.1
(from the pilot) is derived from it now.

## The logical layer: directed links

Replace the undirected `connect` lines of `CFD_Logical::CleanRoomTool` with named dependencies
from the function that receives to the function that provides, each with this doc, so the
functions diagram reads as data flow:

| Name | From (receives) | To (provides) | What flows |
|---|---|---|---|
| gridFromRoom | representTheRoomOnAGrid | defineTheRoom | the room's extent, obstacles and grid settings |
| airflowFromRoom | solveTheAirflow | defineTheRoom | supply, returns, obstacles, fluid properties, solver settings |
| airflowFromGrid | solveTheAirflow | representTheRoomOnAGrid | cells, faces, layout, cell classification |
| airflowFromScenario | solveTheAirflow | runAScenario | the boundary state each interval needs |
| particlesFromRoom | carryTheParticles | defineTheRoom | sizes, particle and surface properties, inlet concentrations |
| particlesFromGrid | carryTheParticles | representTheRoomOnAGrid | cells, faces, layout |
| particlesFromAirflow | carryTheParticles | solveTheAirflow | face velocities and eddy viscosity |
| particlesFromScenario | carryTheParticles | runAScenario | sources and the intervals' timing |
| scenarioFromRoom | runAScenario | defineTheRoom | events and the timeline |
| sensorsFromRoom | watchTheSensors | defineTheRoom | sensor positions, channels, class limits |
| sensorsFromParticles | watchTheSensors | carryTheParticles | the concentration fields, read only |
| recordsFromAirflow | recordAndPresent | solveTheAirflow | flow states and their convergence |
| recordsFromParticles | recordAndPresent | carryTheParticles | frames and budgets |
| recordsFromSensors | recordAndPresent | watchTheSensors | readings and alerts |
| decisionsFromRecords | supportDecisions | recordAndPresent | release records |
| decisionsFromRoom | supportDecisions | defineTheRoom | mountable surfaces, class limits |

The tool's function-connection reading and the functions diagram follow the change.
