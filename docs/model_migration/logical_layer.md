# The logical layer and the requirement classification

Strategy chat, 2026-12-16. Alex approved the eight logical functions and the split of
requirements into capabilities and design constraints on 2026-12-16. This file is the design
prompt 115 builds to; `System-model/03_logical.sysml` holds the functions and the allocations
of the physical parts the model has today.

## The rule

- A **capability** says what the system must achieve. It is satisfied by a logical function of
  `CFD_Logical::tool`. It survives a change of the code that implements it.
- A **design constraint** says how this implementation achieves something: a scheme, a grid
  arrangement, a language, an interface shape tied to the 2D staggered grid. It is satisfied by
  the physical part of `CFD_Architecture::sim` that implements it.
- Every requirement carries `kind` in its `ReqMeta`. Changing a requirement of either kind, or
  its kind, is Alex's decision.

## The functions

| Function | Physical parts allocated today | Allocated when their slice lands |
|---|---|---|
| defineTheRoom | config, scenarios | constants, boundary_registry |
| representTheRoomOnAGrid | mesh | staggered |
| solveTheAirflow | solver_staggered | boundary_staggered, boundary_vents, momentum, pressure, multigrid, stopping, turbulence, forces, the core's flow step and its CUDA port |
| carryTheParticles | particles, boundary_concentration, scalar_scheme, solver_transport | the core's transport step and its CUDA port |
| runAScenario | time_integration | core_backend, scripts/run_scenario.py, device_lock |
| watchTheSensors | monitor | |
| supportDecisions | release_batch, decision_reference, decision_page | placement, the page converter |
| recordAndPresent | io_manager | visual_frames, visualize, march_records |

`scalar_scheme` is shared by the transport solver and the turbulence model: it is allocated to
carryTheParticles now and to solveTheAirflow as well when the flow slice lands.

## The classification

C: capability, satisfied by the function named. DC: design constraint, satisfied by the physical
part named.

| ID | Kind | Satisfied by | Note |
|---|---|---|---|
| REQ-S01 | C | solveTheAirflow | Steady convergence; read with the regime statement of Phase 8. |
| REQ-S02 | C | solveTheAirflow | Validation: Poiseuille. |
| REQ-S03 | C | solveTheAirflow | Validation: cavity. |
| REQ-S04 | C | solveTheAirflow | Mass conservation per cell. |
| REQ-S05 | DC | solver_staggered | SIMPLE. |
| REQ-S06 | DC | solver_staggered, solver_transport, the core | Reference and compiled implementations. |
| REQ-S07 | DC | staggered, solver_staggered | Staggered MAC arrangement. |
| REQ-S08 | DC | pressure, multigrid | Preconditioned conjugate gradient. |
| REQ-S09 | DC | momentum | QUICK advection. |
| REQ-S10 | DC | solver_staggered | Under-relaxation, a SIMPLE setting. |
| REQ-S11 | DC | mesh | Per-axis stretching of a structured grid; 3D may use another mesh. |
| REQ-S12 | DC | boundary_staggered | Wall values on the staggered faces. |
| REQ-S12.1 | C | defineTheRoom | One interpretation of the boundary segments, shared. |
| REQ-S13 | DC | solver_staggered | The face-velocity hand-over in 2D staggered shapes. |
| REQ-S14 | DC | turbulence | The k-epsilon closure. |
| REQ-S15 | DC | turbulence | k and eps positive. |
| REQ-S16 | DC | solver_staggered, solver_transport | Turbulence off reproduces the laminar gates bitwise. |
| REQ-S17 | DC | turbulence | Wall functions. |
| REQ-S18 | C | solveTheAirflow | What a fan-set outlet does to the room. |
| REQ-T01 | C | carryTheParticles | |
| REQ-T02 | C | carryTheParticles | The five sizes. |
| REQ-T03 | C | carryTheParticles | Settling physics. |
| REQ-T04 | C | carryTheParticles | Brownian physics. |
| REQ-T05 | C | carryTheParticles | Conservation. |
| REQ-T06 | DC | solver_transport | The v_ext parameter (ADR-007). |
| REQ-T07 | C | carryTheParticles | Validation: diffusion. |
| REQ-T08 | C | carryTheParticles | Validation: advection. |
| REQ-T09 | C | carryTheParticles | Deposition physics. |
| REQ-T10 | C | carryTheParticles | HEPA efficiency. |
| REQ-T11 | C | carryTheParticles | A uniform field stays uniform. |
| REQ-T12 | C | carryTheParticles | Positivity and boundedness. |
| REQ-T13 | C | carryTheParticles | Turbulent diffusivity. |
| REQ-T14 | C | carryTheParticles | Validation: line source. |
| REQ-T15 | C | carryTheParticles | Vents. |
| REQ-T16 | C | runAScenario | Hand-over at a switch. |
| REQ-T17 | C | runAScenario | Interval sources. |
| REQ-T18 | C | recordAndPresent | Frame and reading cadence. |
| REQ-T19 | C | runAScenario | Restart equals the uninterrupted run. |
| REQ-T20 | C | recordAndPresent | Kill-safe checkpoint. |
| REQ-T21 | C | runAScenario | Restart refused under a changed configuration. |
| REQ-T22 | C | recordAndPresent | Records once after a restart. |
| REQ-T23 | C | runAScenario | Clean-out recovery. |
| REQ-T24 | DC | io_manager | Sweep counts belong to the implicit solve. |
| REQ-C01 | C | defineTheRoom | One source of every parameter; YAML is incidental. |
| REQ-C02 | C | defineTheRoom | Validation at load. |
| REQ-C03 | C | defineTheRoom | Scenarios inherit a base. |
| REQ-C04 | C | defineTheRoom | Constants once. |
| REQ-A01 | C | watchTheSensors | |
| REQ-A02 | C | watchTheSensors | |
| REQ-A03 | C | watchTheSensors | |
| REQ-A04 | C | watchTheSensors | |
| REQ-A05 | C | supportDecisions | Placement scoring and search. |
| REQ-A06 | C | watchTheSensors | Never modifies the fields. |
| REQ-A07 | C | supportDecisions | All-clear times. |
| REQ-A08 | C | watchTheSensors | |
| REQ-V01 | C | recordAndPresent | |
| REQ-V02 | C | recordAndPresent | |
| REQ-V03 | C | recordAndPresent | |
| REQ-N01 | DC | solver_transport | CFL belongs to the explicit scheme. |
| REQ-N02 | C | carryTheParticles | Grid convergence; verified on transport today, a property of the whole chain. |
| REQ-N03 | DC | the core | Compiled parity. |
| REQ-N04 | DC | solver_staggered | Time order of the time scheme. |
| REQ-D01 to REQ-D06 | C | supportDecisions | |
| REQ-D07 | DC | decision_page | The page computes in the browser, pinned to the reference. |
| REQ-D08 | C | supportDecisions | |
| REQ-D09 | C | supportDecisions | Approved 2026-12-30 (prompt 126), after this table was written. |
| REQ-U01 to REQ-U04 | C | supportDecisions | |
| REQ-U05 | C | supportDecisions | Approved 2027-01-01 (prompt 128), after this table was written. |

Counts: 57 capabilities, 19 design constraints, 76 requirements, plus REQ-V04 (approved 2026-12-16), 77 in all.
Obligations (OBL) keep their parents; they inherit the kind of the requirement they derive from.

## Approved with this layer

**REQ-V04 Convergence on record** (approved by Alex 2026-12-16; prompt 115 adds it to the model verbatim, status accepted, with its verification case). Each flow solve shall keep in its run file its residuals at
every outer iteration, its stopping reason and the values its stopping rule read, so that its
convergence can be plotted and checked from the record. Kind: capability, recordAndPresent.
Rationale: the 80x30 adapted-room record (prompt 114, T12) could state only the final residual;
the website's convergence plots need the history (Alex, 2026-12-16).

## What prompt 115 builds

1. The tool reads `CFD_Logical`: the parts of `tool` are valid satisfiers; a capability is
   satisfied only by functions, a design constraint only by physical parts; every requirement
   has a kind; every physical part of `sim` is allocated to at least one function and every
   function has at least one part allocated or listed as pending. Each check with its plant.
2. The satisfy links re-pointed per the table, the kinds set, the register's text unchanged.
3. Generated views: the functions and their connections (the website's Part 2 picture is
   hand-drawn from it), and the allocation matrix.
4. Then the four slices, each allocating its parts as the table says.
