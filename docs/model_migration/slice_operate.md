# Migration slice 3: operating the room (design)

Strategy chat, 2026-12-18. The design prompt 118 builds to, under the charter as amended on
2026-12-14: this file holds the design elements; the builder applies them verbatim, transcribes
the contracts' detail from docs/SYSTEM.md, keeps the bookkeeping, and reports anything here it
finds wrong under "Model feedback". The compiled core's backend, the scripts and the
visualisation are slice 4's.

## What the slice covers

What turns a room and a solver into a run someone acts on: the scenario's events and intervals,
the alert monitor's register requirements, sensor placement and its scoring, the march's record
helpers and the device lock. Their text in SYSTEM.md: section 2.4 (REQ-A01 to A05, REQ-A07; A06
and A08 are in the model), the rows of section 3.2 and section 3.3 for the modules below, and
section 4's blocks `scenarios.py` and `placement.py`. The pilot carried section 4's blocks for
`monitor.py`, `time_integration.py` and `io_manager.py`; what of them the pilot's ledger left to
a later slice comes in here.

## Physical parts (CFD_Architecture)

| Usage | Definition | Module | Role | Functions allocated |
|---|---|---|---|---|
| scenarios | ScenarioManager | src/scenarios.py | modelled (was external) | defineTheRoom (the events), runAScenario (the intervals and their flow states) |
| placement | SensorPlacement | src/placement.py | modelled (new) | supportDecisions |
| march_records | MarchRecords | src/march_records.py | modelled (new) | recordAndPresent |
| device_lock | DeviceLock | src/device_lock.py | modelled (new) | runAScenario |

Each definition's doc says what the module does and what it never does, from its section 3.2
row; where a module has no row (march_records, device_lock), from its module docstring, and the
missing row is listed in the report.

## Items (CFD_Interfaces), at ADR-019 B's level

- **ScenarioTimeline** (new). The events of a scenario in time order, each with its start, its
  duration or none for an initial state, and the change it makes (a boundary state or a source);
  the run's end. IntervalPlan (exists) is derived from it.
- **SensorLayout** (new). A set of sensor positions on the candidate set the configuration
  allows (the mountable surfaces, stands from the configured lower bound), each with its cell.
- **LayoutScore** (new). For a layout over a set of runs: each sensor's detection latency per
  run, the rule it was ranked by (worst case, mean, coverage within a stated time) and its rank
  (REQ-A05).
- **ClearScore** (new). For a layout: each all-clear unit's clear time, the room's clear time
  with the cell that sets it, and the premature interval between them, frame-resolved with the
  frame spacing stated (REQ-A07).
- **DeviceClaim** (new). Which run holds the device, from when; held by one run at a time;
  released when the run ends or its process dies.

## Connections

Derived from the import graph as in slices 1 and 2: an interface where an item of this design
flows, a named dependency with a doc otherwise, every one listed; an import the design cannot
explain is "Model feedback".

## Requirements carried (verbatim, status and dated history kept)

| ID | Kind | Satisfied by |
|---|---|---|
| REQ-A01, A02, A03, A04 | capability | watchTheSensors |
| REQ-A05, A07 | capability | supportDecisions |

The pilot's obligations waiting on REQ-A01 to A04 are derived from them now. Obligations from
section 3.2's rows and section 4's statements for the modules above, each with a verification
case naming the tests SYSTEM.md names; a test that does not run in CI is marked as run on the
machine of record with its report.

## What is left after this slice

Slice 4: the compiled core and its CUDA port (allocated to solveTheAirflow and
carryTheParticles as design-constrained implementations, REQ-S06 and REQ-N03), core_backend, the
scripts (the scenario runner, visualisation), REQ-V01 to V03, section 5's scope, section 6's
decision index and the remaining generated sections. Then SYSTEM.md is archived.
