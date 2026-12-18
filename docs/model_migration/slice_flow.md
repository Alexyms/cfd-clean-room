# Migration slice 2: the flow solve (design)

Strategy chat, 2026-12-17. The design prompt 117 builds to, under the charter as amended on
2026-12-14: this file holds the design elements; the builder applies them verbatim, transcribes
the contracts' detail from docs/SYSTEM.md section 4, keeps the bookkeeping, and reports anything
here it finds wrong under "Model feedback". The compiled core's flow step and its CUDA port are
slice 4's; this slice names them only as the external parts they are.

## What the slice covers

The Python flow solve: the velocity boundary layer, the vents, the momentum predictor, the
pressure correction and its multigrid preconditioner, the outer loop, the stopping rule, the
turbulence model and the obstacle forces. Their text in SYSTEM.md: section 2.1 (REQ-S01 to
S05, S08 to S10, S12 to S18), section 2.6's REQ-N04, the rows of section 3.2 and section 3.3 for
the nine modules, and section 4's blocks `boundary_staggered.py`, `boundary_vents.py`,
`momentum.py`, `pressure.py`, `multigrid.py`, `solver_staggered.py`, `stopping.py`,
`turbulence.py` and `forces.py`.

## Physical parts (CFD_Architecture), all allocated to solveTheAirflow

| Usage | Definition | Module | Role |
|---|---|---|---|
| boundary_staggered | VelocityBoundary | src/boundary_staggered.py | modelled (new) |
| boundary_vents | VentBoundary | src/boundary_vents.py | modelled (new) |
| momentum | MomentumPredictor | src/momentum.py | modelled (new) |
| pressure | PressureCorrection | src/pressure.py | modelled (new) |
| multigrid | MultigridPreconditioner | src/multigrid.py | modelled (new) |
| solver_staggered | FlowSolver | src/solver_staggered.py | modelled (was external) |
| stopping | StoppingRule | src/stopping.py | modelled (new) |
| turbulence | TurbulenceModel | src/turbulence.py | modelled (new) |
| forces | ObstacleForces | src/forces.py | modelled (new) |

`scalar_scheme` is also allocated to solveTheAirflow (the turbulence model uses it), keeping its
allocation to carryTheParticles. Each definition's doc says what the module does and what it
never does, from its section 3.2 row.

## Items (CFD_Interfaces), at ADR-019 B's level

- **FlowState** (new; FlowStatePort carries it in place of its two items). The faces (FaceVelocities),
  the cell-centred pressure, and with the turbulence model k, eps and the eddy viscosity; the
  regime solved (steady mean, or time-accurate); the stop reason; the outer iteration count.
  Constraint: a state whose stop reason is not its stopping rule's is never handed to a consumer
  (the refusal path of Alex's audit).
- **ConvergenceRecord** (new; REQ-V04). The solve's residual at every outer iteration, the
  velocity steps and, with the turbulence model, the eddy-viscosity steps, the stopping rule's
  name, version and the values it read at the stop. Kept with the state it belongs to.
- **VelocityConditions** (new). Per face of the staggered layout, the prescribed velocity the
  boundary layer and the vents impose, from EdgeCoverage; walls at zero.
- **TurbulenceState** (new). k, eps and the eddy viscosity at cell centres, positive at every
  non-SOLID cell (REQ-S15), with the wall treatment's floor stated.
- **ObstacleForceSeries** (new). Drag and lift per obstacle per step of a time-accurate solve,
  and the Strouhal reading derived from them.

Internal hand-offs inside the outer loop (the momentum prediction, the pressure correction's
fields) are not items: they are named dependencies with a doc, since no consumer outside the
flow solve reads them.

## Connections

Derived from the import graph as in slice 1: an interface where an item of this design flows, a
named dependency with a doc otherwise, every one listed in the report; an import the design
cannot explain is "Model feedback".

## Requirements carried (verbatim, status and dated history kept)

| ID | Kind | Satisfied by |
|---|---|---|
| REQ-S01, S02, S03, S04, S18 | capability | solveTheAirflow |
| REQ-S05, S10, S13, N04 | designConstraint | solver_staggered |
| REQ-S08 | designConstraint | pressure, multigrid |
| REQ-S09 | designConstraint | momentum |
| REQ-S12 | designConstraint | boundary_staggered |
| REQ-S14, S15, S17 | designConstraint | turbulence |
| REQ-S16 | designConstraint | solver_staggered, solver_transport |

REQ-S07 gains solver_staggered as a satisfier beside staggered. The pilot's obligations waiting
on REQ-S15 and REQ-S16 are derived from them now. Obligations from section 3.2's rows and section
4's statements for the nine modules, each with a verification case naming the tests SYSTEM.md
names; a test that does not run in CI is marked as run on the machine of record with its
report.

## REQ-V04, built

The solve already holds its convergence series in memory on every backend and writes them to the
steady checkpoint, but not with the finished state. Write the ConvergenceRecord with every flow
state the run file stores, on every backend (the Python reference, the CPU core, the device), and
read it back with the state. A run file written before this reads as "convergence not
recorded", never as an empty series. REQ-V04's verification case stops pending.
