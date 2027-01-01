# Where the project stands

Phases 0 to 7 are complete. Phase 7, the decision tools and the portfolio, closed with a
conditional pass (Alex, 2026-12-31, [gate report](reports/phase7_gate_report.md)). Its two
conditions, the website and the comparison of two rooms, are under What is open. Phase 8, the room
in 3D, has not started.

This page is rewritten, not appended to; `git log` on it gives its history. It points at records
and does not restate their numbers. [The plan](PROJECT_PLAN.md) holds each phase's deliverables
and gates, [the charter](CHARTER.md) what the project is for and who decides what, and the
[system model](../System-model/generated/REQUIREMENTS.md) the requirements.

## What each phase settled

| Phase | What it settled | Report |
| --- | --- | --- |
| 1, foundation | Particle physics, the configuration and the mesh, each checked on its own. | [report](reports/phase1_foundation_report.md) |
| 2, air flow | The first solver leaked air through its walls, so it was rebuilt on a staggered grid. The new one passes the channel and the cavity. | [report](reports/phase2_navier_stokes_report.md) |
| 3, dust transport | Dust stays positive and is conserved. The room's flow is turbulent, so a k-epsilon model was added; how fast it spreads dust was not yet checked against a measurement. | [report](reports/phase3_transport_report.md) |
| 4, scenarios | A run can hold events: a door, a breached filter, dust from a machine, a clean-out. | [report](reports/phase4_scenarios_report.md) |
| 5, alerts and placement | The first sensors saw none of the events; a search over the simulated plumes finds layouts that do. The ranking of layouts is the claim, not a detection time. | [report](reports/phase5_alert_system_report.md) |
| 6, speed | The solver was ported to C++ and then to the graphics card, each port checked against the one before it. A run of the room is tens of times faster on it than on the reference. | [report](reports/phase6_gate_report.md) |
| 7, decisions | The tool answers where sensors go, where dust came from, when the room is clean and what a failure changes. An outside audit found the first answers too good, and they were corrected. | [report](reports/phase7_gate_report.md) |

Phase 7 in its parts:

- [videos of the five scenarios](reports/phase7_visualize.md) and [the website's assets](reports/phase7_site_assets.md);
- [the same release at nine positions](reports/phase7_dust_positions.md), which showed that a
  layout is only as good as the list of events it was chosen on;
- [the batch of releases over the whole room](reports/phase7_decision_batch.md) and
  [the page that answers from it](reports/phase7_decision_page.md);
- [the system model](reports/model_slice_core_retire.md), which replaced the written system
  document;
- [the outside audit](reports/audit_2026-12.md) and its three rounds:
  [the decision tools](reports/audit_round1.md), [the physics](reports/audit_round2.md) and
  [the answers restated](reports/audit_round3.md);
- [the room after two failures](reports/failed_room.md) and
  [one layout for planned failures](reports/planned_failures.md);
- [a room that would not settle](reports/phase7_adapted_room.md), parked until 3D.

Since its gate: [what fixes the hood bench's pocket](reports/bench_fix.md), by the estimate for six
changes and by full simulation for the cheapest.

## What holds today

- The answers are for one room, in a 2D slice, with air at one temperature.
- The flow and the transport are checked against published cases and exact solutions, in all
  three implementations. The dust results have not been compared with a real clean room.
- Every flow behind an answer stopped by the stopping rule. A state that does not settle gets no
  answer.
- A layout's score is quoted on releases kept out of its choice.

## What is open

For Alex:

- publishing the website's pages, which are a draft until he has read them (Phase 7's first
  condition).

For the next prompt:

- the model feedback listed in the Phase 7 report.

For a later phase, each with its record in the Phase 7 report's list of what is carried:

- comparing two different rooms (REQ-D08, deferred to Phase 8 in the model), which waits for a
  second room in 3D (Phase 7's second condition);
- where a sensor that declares the room clean should stand, and what clearing late costs;
- a real counter's sample time, until a counter is chosen;
- flows that cycle instead of settling, the parked room's and the ones in
  [the plan's deferred list](PROJECT_PLAN.md#deferred-the-efficiency-and-clean-up-pass);
- the dust's turbulent spreading in the room itself, checked in 2D only on a line source;
- GitHub issues [53](https://github.com/Alexyms/cfd-clean-room/issues/53) and
  [69](https://github.com/Alexyms/cfd-clean-room/issues/69).

## What comes next

Phase 8 takes the room to 3D. [Its speed probe](reports/phase8_speed_probe.md) measured what ten
minutes of room air cost on this machine's graphics card and which precision that needs. It opens
with an engineering change request, which is Alex's to approve. Phase 9 puts people in the room.
