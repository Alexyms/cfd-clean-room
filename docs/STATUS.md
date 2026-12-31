# CFD Clean Room: Project Status

This is the single current statement of where the project stands. It is rewritten rather
than appended to, so there is never a question of which version is authoritative; `git log`
on this file gives the sequence and the tree state at each revision.

It states conclusions and points at evidence. It does not reproduce measured values. Numbers
live in `benchmarks/results.jsonl`, which the harness writes, and in the reports under
`docs/reports/`. Structure lives in the system model (`System-model/`), whose views
(`System-model/generated/`) regenerate from it and the source tree. Prose that restates either creates a second copy that can drift, and this
project has already lost five months to exactly that.

---

## Where the project stands

Phases 0 and 1 are complete. Phase 2's Navier-Stokes solver is built and validated. ECR-001,
the engineering change request that rebuilt it on a staggered grid, closed on 2026-10-01, and
the phase gate is recorded in `docs/reports/phase2_navier_stokes_report.md`. VAL-001 and
VAL-002 pass on the staggered solver at their amended criteria. The collocated solver it
replaced was retired on 2026-10-02 in the first Phase 3 pull request: deleted from the tree,
kept at the annotated tag `collocated-final`, its stored harness rows kept (`docs/archive/SYSTEM_2026-12-18.md`,
section 4, Retired modules). Phase 3 is most of the way through: the face-velocity interface
the transport solver reads (REQ-S13), the transport configuration and the concentration
boundary module were built in PR 31, and the transport solver itself in PR 32, with all seven
of its gate rows measured and passing (VAL-003, VAL-004 in two rows, VAL-007, VAL-012, VAL-013,
VAL-014). The product configuration's move to `error_estimate` landed with ECR-002 step 8 on
2026-10-15 (prompt 56), which also measured the product room and two layouts. ECR-002 closed on
2026-10-15, and the Phase 3 gate report, `docs/reports/phase3_transport_report.md` (2026-10-16,
prompt 58), is written with ADR-011's planned-against-built table and the comparative claim
stated per metric; Alex set its verdict on 2026-10-16: CONDITIONAL PASS, the conditions
being the report's stated limits, and Phase 3 is COMPLETE. Phase 4 opened on 2026-10-16 with
its design pass, ADR-014 (`docs/ADR/ADR-014-scenarios-and-time-integration.md`, prompt 59),
written before any Phase 4 code as ADR-011 was for Phase 3. Alex accepted it the same day, the
recommendation of each of its twelve decisions as written, with one amendment: equipment vents
on the tools' faces, airflow only (its section J), built as step 0b before the scenario schema.
Its build is under way in the order of its section G. Steps 0 to 5 are built and merged: the
housekeeping, the warm start and the steady checkpoint (`docs/reports/adr014_step0.md`); the
vents; the scenario schema and manager; the run file; tier 1 time integration with the scenario
runner `scripts/run_scenario.py`; and VAL-008, whose criterion row passes (ADR-014 E as built).
Step 4's follow-ups (prompt 66) run the reference clean-out to its end, so section C's ratio and
local field are defined, and close review 64's and test 64's suggestions. Step 6, the cylinder's
transient solve, is split in two (Alex, 2026-10-17): 6a, the time-accurate solve and its order
in time, is built and merged (prompt 67, PR 95); 6b, the clustered grid, lift and drag, the tier-2
route and VAL-022 at the thresholds Alex set the same day, is built and merged (prompt 68,
PR 96). VAL-022 is `docs/reports/val022/val022.md`: Re 100 on the clustered
grid and Re 60 pass, Re 40 fails the lift measure stated before its run in one stage while its
drag shows it steady; run on at a step tolerance of 1e-6 U to t = 600 (prompts 68b and 68c, Alex's
two-stage protocol) it passes the measure on the whole series, at amplitudes near 1e-6 where
every step takes one outer iteration. The onset estimate from the Re 40 and Re 60 growth rates is
44.6 against 51.2 +/- 1 (prediction (h) fails narrowly). ADR-013 decision 3 now allows `pressure_rtol` 1e-4
for tier-2 cases (Alex, 2026-10-18), on the measurement in that report. Step 7 ran the four
reference scenarios on the product grid on 2026-10-28 (prompt 69) and wrote the Phase 4 gate
report, `docs/reports/phase4_scenarios_report.md`, with ADR-014's planned-against-built table:
every flow state converged and the closed room's state is the product row's by its face hash;
the clean-out's recovery outputs are defined; no sensor of the four reads an event scenario
near its threshold; two of the prompt's four predictions failed, the budget residual's 1e-6
line (every budget inside REQ-T05's 1e-4 at every stored frame, the mechanism unknown) and the free-area mean's
100:1 time (not grid-converged between 80x30 and 320x120). The builder proposed CONDITIONAL
PASS with those two as conditions; Alex set the verdict on 2026-10-29: CONDITIONAL PASS with
those two and a third, a turbulent-spreading sensitivity check before Phase 5 reports any
detection result (the report's section "The decision"). Phase 4 is COMPLETE under those conditions.
Phase 5 opened on 2026-10-29 with its design pass, ADR-015
(`docs/ADR/ADR-015-alert-monitoring-and-placement.md`, prompt 70), written before any Phase 5
code as ADR-014 was for Phase 4: Alex's three decisions of that date (a design pass first; the
spreading condition checked both ways, a plane-jet validation row and a sensitivity sweep of the
scenarios to the supply's turbulence and the Schmidt number; placement by arrival maps kept
during the march), eight decisions put to Alex, and probes under `docs/reports/probe70/`. The
first probes ran a plane jet; review 70 found its closed domain confining the jet, and Alex
decided the same day that VAL-024 is a line source in decaying grid turbulence, the breach's
own mechanism (prompt 70b). That probe found the solver's turbulence decaying with the model's
own exponent and its plume wider than the reference in the near field and a fifth narrower
from 80 mesh lengths on, the same on both grids; the primary measurements, digitised on
2026-10-30 (prompt 70c, `docs/reports/probe70/digitised70c.md`), lie on that reference within
5% from 30 to 80 mesh lengths and give the same verdict (on the model rerun at Warhaft's mesh
length, prompt 70d); the filter breach on 160x60 leaves every sensor
outside the plume's threshold contour across the whole supply-turbulence range, and the gate's
320x120 breach at the file's inputs leaves them farther outside it, with the arrival maps
showing where a sensor would have read it. Alex set VAL-024's threshold on 2026-10-30 (the
width within 20% at 20 and 50 M, 80 M reported and carried as a limit) and accepted the ADR
the same day: A in the rounds of prompt 70, B to H as recommended, the counter's sample time
OPEN until a counter is specified. REQ-A01, A03 and A05 are reworded to testable forms and
REQ-T14 added for the width clause (`docs/archive/SYSTEM_2026-12-18.md` section 2). The Phase 5 build is under way
in the order of the ADR's section H. Step 0 (prompt 71) is built on branch
phase5/step0-val024: the Phase 4 coverage debt is paid by tests for each refusal and
fallback the gate report listed, and VAL-024, the line source in decaying grid turbulence,
passes its criterion (`tests/test_line_source.py` on 280x50; the harness rows `val024_280x50`
and `val024_560x100`), merged as PR 99. Step 1 (prompt 72, branch phase5/step1-sweep,
2026-10-31) ran the sensitivity sweep of ADR-015 B with a sixth arm and the clean-out's
third grid (`docs/reports/phase5_sensitivity.md`): no sensor's cell is reached by any plume
at any arm that ran, on either grid; the breach at the widest arm brings the gap sensors'
readings inside the resolved range on 160x60; two flow states did not converge within the
solver's cap (the widest inputs on the product grid, the door's open state at the file's
inputs on 160x60) and are reported, not fixed; the clean-out's free-area mean 100:1 time
forms an arithmetic series over the three grids and stays comparative, while the cells
not recovered at 240 s are the same region on the three grids to within one cell of the
finer grid at each refinement. It was merged as PR 100. Step 1 meets Phase 4's conditions 2
and 3 (2026-10-31). Condition 3: no sensor detects any event scenario at any input arm that
ran; the coarse grid's threshold contour bounds the fine one's from outside, so the `widest`
runs missing on 320x120 cannot bring a contour nearer a sensor. Condition 2: the clean-out's
mean 100:1 ratio rises by the same step at each refinement (3.0, 3.91, 4.77 on 80x30, 160x60
and 320x120), no order is observed, and so it and the local recovery field stay comparative,
not numbers of the room. The two flow states that did not converge within the cap are an
open item in `docs/PROJECT_PLAN.md`'s deferred table. Step 2 (prompt 73, branch
phase5/step2-monitor, 2026-10-31) built the alert monitor (`src/monitor.py`): it reads every
sensor after every step, opens an alert at the first reading at or above the class's threshold
and closes it at the first below, leaves the fields untouched, and its table is in the run
file and its state in the checkpoint. VAL-009 passes, and the thresholds may be given as an ISO
class number. It was merged as PR 101. Step 3 (prompt 74, branch phase5/step3-arrival,
2026-11-01) built the arrival maps: for every run, per contaminating event, size class and
cell, the first step time at or after the event's start at which the cell is at or above
its threshold, kept every step, carried across a restart and written to the run file. Each
sensor's detection latency per event is in the run's record and summary, read from the
monitor and from the map, and the two agree to the step. Older run files' maps are rebuilt
from their stored frames, flagged as resolved only to the frames, and those maps miss the
cells at or above their threshold only between two frames. Review and test 74 ran; prompt 74b
closed the one missing test (a frame at an onset's own time) and the Suggestions on the same
branch before its pull request. Step 4 (prompt 75) builds the placement search on those maps:
a layout is scored by lookup over every scenario's events and classes, the candidate cells
are the ones within a stated distance of a wall, the ceiling or an obstacle, and the best
layout of a count is searched, exactly for the worst case at any count. On 80x30 the file's
four sensors detect nothing in the three event scenarios; the searched four detect the breach
and the dust release, and no mountable cell at the stated 5 cm reaches the door's plume on
that grid. Review and test 75 ran; prompt 75b fixed their one missing test, let a Phase 4 run
file restart under the new configuration section, and made the integration test assert the
result above, on the same branch before its pull request. It was merged as PR 103. Step 5
(prompt 76, branch phase5/step5-gate, 2026-11-05) first changed the candidates' rule, since on the
product grid a sensor could have been mounted inside the open doorway. It then ran the four
reference scenarios on the product grid with their maps, and those runs equal the Phase 4 gate's
bitwise, so Phase 5 changed nothing the march computes. `docs/reports/phase5_alert_report.md`
holds the latencies. Review and test 76 found Suggestions only, and on 2026-11-07 Alex decided
that a counter's inlet may stand on the floor on a stand, that a release's source box is not a
candidate, and that detection and the all-clear are separate roles; the orchestrator added the
door's seal leak as a fifth scenario (prompt 76b, the same branch). On 2026-11-08 Alex set the
stand's height band to 0.1 to 1.2 m and carried the all-clear sensor's position open (prompt 76c).
The file's four sensors detect nothing in the four event scenarios. On the mounting surfaces a
searched layout detects the breach and the dust release and neither the door nor the seal leak;
with stands from 0.1 m it detects all four, the seal leak within a second from a stand by the
doorway. Every layout that detects declares the room clean while a pocket is still contaminated.
The clean-out's room does not clear by the run's end, and the all-clear score counts only
clearing early, so where an all-clear sensor goes waits on a cost for clearing late and a
clean-out run until the room clears. The claim is the ranking of layouts,
which holds across the two grids, the middle of the order inverting on 80x30 by candidacy,
and the sweep's arms, not any latency's value.
`docs/reports/phase5_alert_system_report.md` is the gate report. Alex set the verdict on
2026-11-10: CONDITIONAL PASS, carrying Phase 4's condition on the budget residual's mechanism,
due before Phase 6's finer grids (the report's section "The decision"). The all-clear
requirement's reporting half is adopted as REQ-A07; the all-clear sensor's position and the
dust's single release position are carried open. Phase 5 is COMPLETE under that condition.
Prompt 77 (PR 106, `docs/reports/budget_residual_mechanism.md`) found the residual's mechanism:
the implicit diffusion solve stops on its largest cell residual, Jacobi is not conservative
before it converges, and the unfinished part is booked nowhere; every other part of the step
closes to rounding. Alex set condition 1 met on 2026-11-12. He kept REQ-T05 at 0.01% with a
stated basis and required the accumulated leftover to stay below it by construction: the
leftover booked, the solve budgeted per step, a run that reaches the limit refused (prompt 78),
then the product scenarios and the placement run again (prompt 79).
Prompt 78 (PR 108) built it, with ADR-016, which Alex accepted on 2026-11-14: the leftover is
booked, each step's solve stops within its share of a tenth of the limit, and a run that
reaches the limit is refused, so the budget closes to rounding. Prompt 79 (PR 109,
`docs/reports/rerun79.md`) ran the product grid, the whole sensitivity sweep and the
placement again on it. No conclusion of either gate changed; the 320x120 dust release's
accumulated leftover is 1.4e-6 of its supply, about seventy times inside REQ-T05. On
step-resolved maps the product layout is within 68 ms (2.5%) of each sweep arm's own search
in worst case, where the frame-resolved tables showed a tie.
Prompt 80 (PR 111, `docs/reports/cumulative_counts.md`) measured what ISO 14644-1's cumulative
counts do: no Phase 5 conclusion changes, single channels alarm up to 42% sooner on 80x30,
and the room clears later or at the same time. Alex decided on 2026-11-14 to build
cumulative counting (prompt 81) and to re-score the sweep from its stored frames rather than
run it again.
Prompt 81 (PR 113, `docs/reports/cumulative_build.md`) built it: the monitor, the arrival
maps, the clear times and the room recovery read the channels, every record says which
counting it holds, and placement refuses to mix the two. No Phase 5 conclusion changed.
Prompt 82 (PR 114, `docs/reports/search_scaling.md`) measured the exact placement search:
as built it reaches 27 units; an enumeration of combinations of maximal masks reaches 63,
about nine dust release positions, on tables too easy to show which method real positions
need. On 2026-11-15 Alex approved nine release positions and deferred their runs, with the
other exploration runs on this room, until after the Phase 6 port: they ask product
questions that the port answers in minutes, not hours, and that are better asked in 3D.
Phase 6 opened with its design pass (prompt 85, ADR-017 accepted on 2026-11-16), and its first build step, the toolchain (prompt 86, `docs/reports/phase6_toolchain.md`), set up WSL2 and `core/` with one block and showed the Python reference under Linux making every decision of the Windows records, inside the noise band's first tier. Step 2's first half (prompt 87, `docs/reports/phase6_scalar_flux.md`) ported the explicit face flux, QUICK with the UMIST limiter and the vents, bit for bit the reference on planted inputs and on calls captured from real runs; round 1 (prompt 87b) pinned each of the binding's refusals by removing it and timed the flux on developed fields, where the core's advantage over the reference is smaller than on the nearly empty captured field. Its second half (prompt 88, `docs/reports/phase6_scalar_implicit.md`) ported the implicit solve: the Jacobi path bit for bit the reference and the conjugate gradient path at the reference's iteration count on every solve captured from real runs, though on a developed field the core's solve is far from the tenfold speed-up predicted. A performance pass on both kernels (prompt 89, `docs/reports/phase6_scalar_perf.md`) then fixed the loop style the later modules follow and made the solve and the flux about twice as fast under the project's compiler flags, with every result bit for bit as before. Its round 1 (prompt 89b) built the core for `-march=x86-64-v3`, a flag decision of Alex's, with the flux's limited QUICK face value as a block, which made every kernel faster again. Step 3's first half (prompt 90, `docs/reports/phase6_class_step.md`) ported one particle class's time step with its budget and breach test: bit for bit the reference on planted steps and on steps captured from five real runs, a vented room with a recirculating discharge among them, and several times faster than the reference on the developed 320x120 frame. Its round 1 (prompt 90b) answered review and test 90, which found no defect in the port and two tests missing: one core solver is now taken through thirteen intervals, and recirculating pairs are planted on every kind of face of a SOLID cell, each against the reference; the binding returns plain data and imports nothing from the reference. Step 3's second half (prompt 91, `docs/reports/phase6_march.md`) ported the step loop with the fields resident in the core: whole scenario runs stepped through the core, the 320x120 dust release among them, equal the Linux reference bit for bit at every output step and in every decision, which closes step 3's gate. Its round 1 (prompt 91b) answered review and test 91, which found no defect in the port and three rules untested: the march's stop on a breach of ADR-016's limit and on a refused step, the within-spec rule and the restore of the recovery state; each is tested against the reference now, the held clean-out is restarted from before and from inside its within-spec stretch, and the binding's refusals and guards are pinned one by one. Step 4's first half (prompt 92, `docs/reports/phase6_momentum.md`) ported the momentum predictor's steady path, bit for bit the reference's in every output on planted calls and on calls captured from warm-started solves of four rooms; its round 1 (prompt 92b) wrote the module per direction, on Alex's decision of 2026-11-23, with every value as before. Its second half (prompt 93, `docs/reports/phase6_pressure.md`) ported the pressure correction and its multigrid: the elementwise blocks bit for bit the reference's and every correction captured from five rooms at the reference's conjugate gradient count with its fields inside 1e-12, with a correction under five times faster than the reference's on the 320x120 state. Its round 1 (prompt 93b) pinned NumPy to 2.4 (Alex, 2026-11-24), replaced the pseudo-inverse's criterion by one on its condition against a 60-digit referee, which the core and NumPy meet on every system, and found that the corrected velocity's proposed criterion does not hold, the mechanism being another; its choice is Alex's, who decided on 2026-11-25 that no scale is adopted for it. Step 5's first half (prompt 94, `docs/reports/phase6_turbulence.md`) ported the turbulence model's steady step and the wall functions: every elementwise block is bit for bit the reference's where NumPy calls the C library's log and pow, which on a processor with AVX-512 it does not by default (Alex's decision of 2026-11-25 on how the two are compared), every captured solve of k and eps stops at the reference's count, and a step with its conditions is about four times as fast as the reference's on the 320x120 state, under the fivefold predicted, most of it in the conjugate gradients of step 2. Its round 1 (prompt 94b) answered review and test 94, which found no defect in the port and one rule untested, an open top or left edge of the small rooms; it is pinned now, `advance` refuses the conditions it forms as the reference's step does, the model's `tol` and `max_iter` are bounded, and Alex's decision on the elementary functions is in ADR-017 G. Step 5's second half (prompt 95, `docs/reports/phase6_flow.md`) ported the stopping rule and the steady solve's outer iteration with the fields resident: every whole solve of its gate, the 80x30 and 160x60 product rooms and the cavity from rest and the door leak's open state warm-started from its closed one, stops for the reference's reason at the reference's outer count with every flow field inside its measured spread, which closes step 5's gate, and the 160x60 solve from rest is about seven times as fast as the reference's. Step 6's first half (prompt 96, `docs/reports/phase6_backend.md`) put the core behind the key `solver.backend`: the five product scenarios on 80x30, run end to end through the scenario runner on each backend, make every decision of the reference's runs, stop at its outer counts with every field inside the measured spread, and the dust release runs more than ten times as fast on the core; under the reference every result is as before. Its round 1 (prompt 96b) reads a class field's middle tier and a clear time as ADR-017 H states them, pins every item of the comparator and the placement with a planted run-file test, names the backend in a run file whatever route made the configuration, and breaks the import cycle between the core's module and the scenario run. Step 6's second half (prompts 97 and 97b, `docs/reports/phase6_end_to_end.md`) ran the product grid: the five product scenarios on 320x120 and the probe's two 160x60 runs make every decision of the reference's on the core, stop at its outer counts with every field inside the measured spread, give its placement and keep every steady validation row's verdict, and the 320x120 dust release runs nearly seven times as fast, under the eightfold predicted. The noise band on 320x120 exceeded two of ADR-017 H's limits under a tolerance 1% tighter; a probe of the implicit solve's sweep counts traced that to stops flipped by one Jacobi sweep after the release, none of which lies within a port's rounding of its threshold. Alex kept the limits on 2026-11-27, resting on 320x120 on ten times one flipped stop's measured effect, with the run file's per-step sweep counts carried to step 7, and step 6 is done. Step 7's first pass (prompt 98, `docs/reports/phase6_cuda_design.md`) built the CUDA toolchain behind `CFD_CORE_CUDA`, measured the device and found its elementwise arithmetic and fixed-order sums bit for bit the CPU core's and its log, pow and exp not the C library's, and proposed ADR-018, the CUDA design. Its round 1 (prompt 98b) corrected two instruments of the probe, the parity comparison, which now counts a difference in any bit, and the profile's window, which now starts at the onset, and made every record again without moving a verdict or a count of a parity set; it also recorded Alex's six answers of 2026-11-29, which accept ADR-018: every stage ported bit for bit the CPU core's first, the elementary functions' device form taken from Arm's optimized-routines while the CPU core keeps the system C library, the `cuda` backend running the stages ported so far, the sweep counts in the run file as the step's first port prompt, a quarter as the margin for single precision, and WSL2 the platform of record. Its second pass (prompt 99, `docs/reports/phase6_sweep_counts.md`) put each step's Jacobi sweep counts in the run file from both backends, had the comparator count the flipped stops and read a class field's middle tier against them, and accepted `solver.backend: cuda` with no stage yet on the device, its runs the core's bit for bit. Round 1 (prompt 99b) answered the review and the test: the cap flag and the middle tier's clauses are pinned by tests, the flip effects apply to the product room alone, and a restart of a file from before the counts leaves them unknown. Its third pass (prompt 100, `docs/reports/phase6_device_run.md`) built the machinery the port runs on, the device's run object, the reduction plans, CUDA graphs with the stop read on the device and block functions shared with the CPU core, each bit for bit the CPU core's on planted work. Its fourth pass (prompt 101, `docs/reports/phase6_device_class_step.md`) put the first stage on the device, the class step, bit for bit the CPU core's on planted, captured and chained steps, and about three times the CPU core's speed on the product grid. Its round 1 (prompt 101b) pinned the behaviours the step's tests missed, and measured where the step's time goes: the kernels' own durations, not the nodes, so what cuts it is in the kernels. Its fifth pass (prompt 102, `docs/reports/phase6_device_march.md`) put the march's loop on the device, every class stepped at once and the step's observation and stops read there: the five product scenarios on both grids run under `solver.backend: cuda` with every dataset of their `core` runs bit for bit, and the march's window on the product grid runs more than four times as fast on the device as on the CPU core as the scenario runner drives it. Its round 1 (prompt 102b) removed the two forms of the march's sums that lost, on Alex's decision, pinned the five rules of the march that no test failed for, and checked the three CPU kernels the branch rewrote against the compiler's vectorisation report and main's time. Its sixth pass (prompt 103, `docs/reports/phase6_device_pressure.md`) put the pressure correction and its multigrid on the device, every block, every captured correction and every product scenario run bit for bit the CPU core's, but a correction on the product grid runs slower there than on the CPU core, the coarsest level's eigensolver in one block most of it, and the choice of where to form it waits for resident solves (ADR-018 F). Its round 1 (prompt 103b) pinned the conjugate gradients' restart after a missed confirmation, the outlets and the cap the backend hands the device, and the two failure paths of the new corrector, and measured the option against whole solves: its advantage was a warm device's, which takes longer once it has been given only short bursts of work for some seconds. Its seventh pass's first half (prompt 104, `docs/reports/phase6_device_elementary.md`) gave the device the C library's `log`, `exp` and `pow`, from Arm's sources fused where this machine's library fuses, bit for bit on every argument tried, and the momentum predictor, bit for bit the CPU core's and several times as fast on resident arrays. Its second half (prompt 105, `docs/reports/phase6_device_flow.md`) put the rest of the flow solve on the device, so that under `cuda` the whole run is there, every block, captured call, outer iteration, scenario run and restart bit for bit the CPU core's, and the product grid's steady solve from rest more than twice as fast as on the CPU core in either form of the coarsest pseudo-inverse; the form of the coarsest pseudo-inverse is Alex's to choose on its measurement. The eighth item's opening (prompt 106, `docs/reports/phase6_fp32_ceiling.md`) and its round 1 (prompt 106b) found no error of ours under compute-sanitizer, with each report sorted by its evidence and the tools shown to report a true error planted in a loop body's kernel once they keep the context; measured single precision's ceiling on the 320x120 run, where only the Jacobi sweeps could save a quarter, and only at zero time; and found both the flux and the sweeps in float outside the band, so no stage moves to single precision. A pass before the ninth item (prompt 107, `docs/reports/phase6_host_work.md`) took the march's host work a call at a time and, under `cuda`, let it run while the device works, with every run file as it was (the host's own work cut by less than half over the whole report, 0.602, the reading the prompt names (prediction (b) fails), and by more than half in the device's process from its first CUDA call to its last, 0.439, a window chosen after the runs; the run's time cut by less than the 15 per cent predicted (prediction (c) fails)), and gave the shared device a lock and a resume after its error 719. Its round 1 (prompt 107b) scored (b) on the reading the prompt names, pinned the rules no test had (the clean-out's hold in the batched march, the byte comparison, the monitor's threshold rule, the resume's decisions without a device, the lock's waits) and made the lock refuse a descriptor that is not its file. The ninth item and the phase's gate (prompt 108, `docs/reports/phase6_gate_report.md`) passed a `cuda` run's interrupt to its child with a grace period, ended the child with its runner, removed the device form of the coarsest pseudo-inverse with every run file as it was, and measured the benchmark: every `cuda` run the CPU core's bytes but for the stage list and the configuration's record, every run against the reference in the band's first tier, the validation rows' verdicts kept, and the 320x120 dust release end to end 46.4 times faster under `cuda` than under the reference (the median of three sessions; prediction (d) asked 30) and 6.5 times faster than under `core`, and 27 and 13 times faster than the reference on 160x60 and 80x30. Its round 1 (prompt 108b) measured coverage across child processes and both platforms and brought it to every statement and branch. Alex gave Phase 6's gate PASS on 2026-12-09.

Phase 7 opened on 2026-12-10 with its first step, the animated visualizations (prompt 109, `docs/reports/phase7_visualize.md`). `scripts/visualize.py` draws each scenario's run file as a video: one counter channel in the air on one scale for all five scenarios, the line at its limit, the moving air, and the configured and the searched sensor layouts with a strip of their states. Its round 1 (prompt 109b) replaced the first pass's streamlines, which drew the arrowheads of both flow states on every frame of the door's and the seal's videos, with tracers carried by the stored flow at the air's speed times the playback speed, so the air is never shown slower than the plume it carries. Its data side, `scripts/visual_frames.py`, reproduces the orchestrator's independent reference numbers but two last digits, which the reference rounded twice (the report says which). Two findings shaped it, and REQ-V02 and REQ-V03 were reworded on them (Alex): the particle sizes look alike in the air and differ in what deposits, shown in a separate figure, and the configured sensors detect none of the four releases. The clean-out's frames show both layouts all off while part of the room is still above the limit; when the room is clean stays an open question. The portfolio page and the final README are later steps.

Step 2 (prompt 110, 2026-12-11, `docs/reports/phase7_dust_positions.md`) asked whether the searched layout catches a release it was not chosen on. It does not: run at the nine release positions Alex approved, it detects only the two on the litho tool's left half, and the configured layout only the two on the server rack, since each release's plume is narrow and reaches only the sensors in its own gap or on its own sweep. The search places sensors well for the events it is given, and a layout is only as good as its list of events; the mean rule's greedy search needs seven sensors to detect all twelve events scored, an upper bound on the fewest. The orchestrator's backward maps, the basis of the decision tools in 2D, predicted every sensor's reading on the new releases within their stated factor. Every prediction held; one plume (the release at 5.1 m) also comes down the far side of its tool, which the mean flow alone does not show. No layout is adopted: the layout and the count are Alex's.

The system model's pilot (prompt 111, 2026-12-11, `docs/reports/sysml_pilot.md`) is built and waits for Alex's acceptance. ADR-019 moves the system's structure, interfaces, requirements and their verification out of `docs/archive/SYSTEM_2026-12-18.md` into a SysML v2 model that a program checks against the code, and `docs/CHARTER.md` now says what the project is for and who decides what. The pilot slice is the transport march: its model under `System-model/` compiles in the OMG Pilot kernel, locally and offline, with no error and no warning; its sixteen requirements are SYSTEM.md's rows word for word; and `scripts/sysml_tool.py` fails on an import the model does not connect, a requirement no part satisfies or no case verifies, a named test that does not exist or did not pass in the test run, and a drawing of something the model no longer holds. `docs/model_migration/ledger_transport.md` shows where every covered paragraph of SYSTEM.md went. The slice's text is still in SYSTEM.md, which stays the reference for everything else until its slice lands (ADR-019 G).

The decision tools in 2D began with their first step (prompt 112, 2026-12-11, `docs/reports/phase7_decision_batch.md`). The four questions (where sensors go, where a release came from, how long until the room is clean, what share of simulated releases a layout detects) rest on one batch of forward runs: the equipment dust release moved to each spot of a lattice over the room's air, each run read into a record per unit release. The batch (`scripts/run_release_batch.py`), the Python reference that answers the four questions from its records, and the record's contract in the system model are built and tested on 80x30; two spots timed on the product grid reproduce prompt 110's runs bit for bit, and the gate chose the lattice's spacing from their times. The product batch is Alex's to run overnight; prompt 113 builds the page against the record. The same step carried Alex's preamble for the model: its diagrams drawn as five views that the renderer draws whole, the kernel's address pinned in its environment and the kernel run offline, and the pilot's eleven obligations raised to requirements.

The second step (prompt 113, 2026-12-14, `docs/reports/phase7_decision_page.md`) built the page. From the overnight batch's records (422 release spots, every sensor point kept, 7.5 MB as page data) it states the four answers first for any layout a reader places, with every assumption beside them, and computes them in the browser, nothing fetched; it opens double-clicked or served and answers any change within a tenth of a second. Its arithmetic equals the Python reference's on every value of a fixed set of states, on the product's data and on a small batch in CI, and each of five planted defects breaks that. At the default floor the room's four configured sensors detect 20% of simulated releases and the best four 59%; the best layout puts its sensors at stand height beside the floor returns. Of prompt 112's predictions, (b) and (d) hold and (c) holds in part: ten of the 33 spots the room does not clear within the run lie in the slot between the hood bench and the right wall, a place it did not name. Placing the page on the website is a later prompt, and publishing is Alex's.

The third step (prompt 114, 2026-12-15 to 16, `docs/reports/phase7_adapted_room.md`) carried
prompt 113's page fixes, among them no sensor stand below 0.5 m, which moves the room's best four
up from the floor returns, and set out to add a second room: an ordinary room converted to ISO 7,
with two ceiling diffusers mixing the air. Its steady flow did not settle on the product grid or
on one twice as coarse; a diagnosis tied the cycle to the turbulence model's coupling with the
flow. Alex parked that room until Phase 8, in 3D with a time-accurate turbulence solver: a 2D
slice is a weak stand-in for a mixing room. Its configuration is kept as a finding, and the
requirement to compare two rooms (REQ-D08) is in the model, waiting on a second room.

The model gained a logical layer (2026-12-16, approved by Alex): eight functions saying what the
tool does whatever code does it, the modules allocated to them, and each requirement classed as a
capability, which a function satisfies, or a design constraint, which a module satisfies. Prompt
115 (`docs/reports/model_logical_layer.md`) taught the model's checker that layer, so a
requirement satisfied in the wrong layer, a requirement with no class and a module or function
left unallocated each fail, and re-pointed the model's requirements as the classification says,
with the new REQ-V04 (a flow solve's convergence kept in its run file) waiting on the flow slice.
It also made the decision tools' Python reference choose sensor places under the no-stand-below
0.5 m rule by default, as the page does: the best four sensors' share falls from prompt 113's
figure to the page's own, the configured four's is unchanged (its tables, T1).

The first of four migration slices that move what `docs/archive/SYSTEM_2026-12-18.md` alone still holds into the
model (prompt 116, 2026-12-17, `docs/reports/model_slice_foundation.md`) carried the foundation,
the modules every other part reads before any field exists: the configuration, the physical
constants, the boundary registry, the mesh and the staggered layout. They are parts of the model
now, with the data contracts they hand over (the configuration's parameter groups, the grid, the
field layout, each edge's coverage), every import between them and the model's other parts
connected, seven requirements carried word for word with their obligations and the tests that pin
them, and the logical layer's links between functions given a direction, so its diagram reads as
data flow. The ledger beside it, `docs/model_migration/ledger_foundation.md`, shows where each
covered paragraph of SYSTEM.md went. The design was the strategy chat's
(`docs/model_migration/slice_foundation.md`), and what the build found in it is in the report's
Model feedback. The text stays in SYSTEM.md until the last slice lands.

The second slice (prompt 117, 2026-12-17, `docs/reports/model_slice_flow.md`) carried the flow
solve: the velocity boundary and the vents, the momentum predictor, the pressure correction and
its multigrid preconditioner, the outer loop, the stopping rule, the turbulence model and the
obstacle forces are parts of the model, with the flow state, its convergence record, the velocity
conditions, the turbulence state and the obstacle forces as the contracts between them, every
import connected, and sixteen requirements carried word for word with their obligations. It also
built REQ-V04: every flow state a run file stores now keeps its convergence record (the residual
at every outer iteration, the stopping rule's window, name and version, and what the rule read at
the stop), on the reference, the CPU core and the device, and a file written before reads as
convergence not recorded. Its ledger is `docs/model_migration/ledger_flow.md`. Every configuration
section now refuses a key it does not take.

The third slice (prompt 118, 2026-12-17, `docs/reports/model_slice_operate.md`) carried what
turns a room and a solver into a run someone acts on: the scenario manager, sensor placement and
its scores, the march's records and the device's lock are parts of the model, with the scenario's
timeline, a sensor layout, its score, its all-clear reading and the device's claim as their items,
every import connected, and the alert requirements REQ-A01 to REQ-A05 and REQ-A07 carried word for
word, the eight obligations that waited on them derived. Every part the architecture names is now
modelled; the compiled core's backend is the one module left for the last slice. A flow solve's
convergence record is now checked under both stopping rules on both CPU backends, and CI runs the
core's checks of it; the run comparison says that it leaves the record out, and why. Its ledger is
`docs/model_migration/ledger_operate.md`.

The fourth and last slice (prompt 119, 2026-12-18, `docs/reports/model_slice_core_retire.md`)
carried the compiled core, its CUDA port and their backend, and the scripts that run a scenario,
run and convert the release batch and draw the frames, with REQ-S06, REQ-N02, REQ-N03 and REQ-V01
to REQ-V03; no obligation waits on a parent any more, and the model holds every requirement the
register held. With it `docs/SYSTEM.md` is retired: it is archived unchanged as
`docs/archive/SYSTEM_2026-12-18.md`, and nothing reads it. Its system description and scope are
the model's `CFD_Context`; its requirements, cascade and contracts are the model's
(`System-model/generated/`: REQUIREMENTS.md, RTM.md, DSM.md, ICD.md); its dependency graph,
components, runtime edges and fingerprint are the generated `COMPONENTS.md`, which `views
--check` compares with the source; its decision table is `docs/ADR/INDEX.md`, generated from the
ADR and ECR files, ADR-001 to ADR-007 among them as files transcribed from its rows; the scope
change process is the charter's section 5; and its history stays with the archive. Where each
sentence went is `docs/model_migration/ledger_core_retire.md`.

An independent audit (`docs/reports/audit_2026-12.md`, PR 153) is being acted on in three rounds.
The first (prompt 120, 2026-12-18, `docs/reports/audit_round1.md`) fixed what was wrong without
changing a flow solve, the core or a computed field: tracing a release now refuses a release
time after the first alarm and judges the quiet sensors over the time watched; the clean time
has one definition in the batch, the reference and the page, and the page's median is a true
median; sensor candidates follow four stated rules (no sensor low in the room, on a stand over a
floor return, on the door or in a gap too narrow to reach); a march refuses a flow state its
stopping rule did not stop unless told otherwise, and the batch records which flow it ran on;
the budget's leftover is stated apart from its closure; and CI's model check reads the core
job's results and shows a requirement left unverified. The decision page's data waits on
prompt 121's batch, since the existing records do not show their flow converged; prompt 121
changes the physics and the stopping rule and reruns everything, and prompt 122 restates the
headline and the page's disclosures on its records.

The second round (prompt 121, 2026-12-19 to 20, `docs/reports/audit_round2.md`) changed the
physics and the stop in all three backends: the wall cells' eps and production at the scalable
form's virtual distance, deposition by Lai and Nazaroff's (2000) model at each wall face's friction
velocity in place of the 1 mm film (VAL-025 against their figure 4, inside 10%), buoyancy and
settling through the room's openings, and the stopping rule's version 6 (every live cell, an exact
fixed point, no stop on a capped or unconverged inner solve, a hold of 10 iterations, each
transient step held to the imbalance bound), with round 1's door clearance, per-step leftover and
per-size clean times. The new held eps left the product room's flow cycling at one wall cell by
the hood bench; linearising that cell's k sink on its own held eps (Alex) cured it, and VAL-019
and VAL-020 now stop by the rule too. The cylinder (VAL-022) runs at `pressure_rtol` 1e-8 so each
step meets the bound (Alex). Every validation verdict of record holds, and the product's bulk
speeds, detections and clean times move by under 3%. The release batch is still to be rerun under
the new rule before prompt 122.

The third round (prompt 122, 2026-12-20 to 28, `docs/reports/audit_round3.md`) reran the release
batch on a flow the rule stopped, with a frame every 100 steps, and restated the decision tools'
answers from it in generated tables (`docs/reports/probe122/tables122.md`). Of the nine
predictions committed before the runs, eight held; P8, the time-step study's, missed on the peak
time of points the release never brings to the floor (Alex, 2026-12-28: scored as first scored,
after its rule had been narrowed in a commit labelled `docs`). The best four's coverage is now stated as it holds on releases
held out from their choice (cross-validation) beside the in-sample figure and the configured
four's, with how often each position is chosen again, the noise floors, the clean time's tail and
the spots never shown clean, and backtracking's spread; a time-step study at three Courant numbers
moved no detection or clean time by a frame, nor the detecting sensors' peak times. The page now always shows its scope and limits,
the clean time's tail and the tracings' spread, and warns when one sensor alone fired, which is
every detection of the best four. Spatial block cross-validation, a stress test, shows the best
four chosen on one part of the room do not carry to another.

The website's assets (prompt 123, 2026-12-28, `docs/reports/phase7_site_assets.md`) change no
computed answer. The decision page is laid out for someone who has never seen the project: the
placement answers and their map first, every setting's value and default and three short limits
beside them, the full limits below, and every file, check and record name in one closed block at
the end. The five scenario videos are redrawn from the current solver's runs with the best four
beside the original four, in plain words; at the class limit the best four see the dust release
and the breached panel, and neither layout sees the open door or the leaking seal.
`scripts/site_figures.py` writes the website's figures from the release records.

The room after two failures (prompt 124, 2026-12-29 to 30, `docs/reports/failed_room.md`) replaces
the website's estimates with release records of the room with vented machines, as designed and with
a run of ceiling filters missing and two floor returns blocked. The failed room clears more slowly,
and many more of its releases are not shown clean, most of them in the two aisles whose returns
are blocked. The configured four and the room's own best four detect more there, because the dust
spreads. No layout is proposed with
a sensor on a machine's vent, a sentence of REQ-D04 since 2026-12-30 (Alex). REQ-D08 stays open: it
was written for a converted room, which waits for 3D. `scripts/site_data.py` writes each room's
data file for the website.

One layout for the failures the user plans for (prompt 126, 2026-12-30,
`docs/reports/planned_failures.md`; REQ-D09, Alex) is chosen over a list of room states, each
answered by a quick estimate (`src/quick_estimate.py`) that passes its gate against all three full
batches. Four sensors chosen over twelve planned states lose 1.5 points in normal running on the
full batch and gain 5.9 in the default room and 16.0 after the two failures. The layout protects
against the failures listed and promises nothing about others: of the four held-back states, one
pair of planned failures is worse under it than under the layout for normal running. Two states
whose flow does not settle, filters missing over x 3.4 to 4.8 m and over x 4.8 to 6.2 m, have no
answer.

The product room itself has never been solved, and on 2026-10-04 it was found that the laminar
flow solver does not solve it. Its Reynolds number on the room height is
about ninety thousand and its cell Reynolds number on the product mesh about twelve hundred; the
solver was validated at 5 and 100. As committed the solve diverges within sixty outer
iterations, and on a coarse copy of the room it diverges at the real viscosity, at ten times it
and, given long enough, at a hundred times, while at a thousand times its residual keeps
falling; heavier under-relaxation keeps it bounded without converging. The pressure outlets let
air into the room with no condition of its own, and the outlet measurement of prompt 33b (the
report, section 8) found air entering through them in every run that diverges, the divergence
sitting at the hood exhaust at ten times the viscosity. Giving the entering air a condition, or
fixing the hood's flow, moves and delays the divergence and converges nothing above a hundred
times the viscosity, and on the product mesh the growth starts inside the room before any outlet
face reverses. Those runs used the solver's one momentum sweep per outer iteration; with ten, the laminar
coarse room converges at real air and at ten times its viscosity (test 34b, step 0's report
section 7.6), so on that grid the non-convergence was the one-sweep iteration repelling a steady
solution that exists, not the Reynolds number.
All of that was measured with the copy at every open outlet. The outlet probe of ECR-002
step 3 (`docs/reports/ecr002_step3_outlet_probe.md`, sections 7.3 and 7.7) corrects it on the coarse
room: at one momentum sweep, the copy at every open return fails at Re 895 and 8,950 with or
without the reversed faces held shut (arms A and A-open), while fixed-flow outlets converge at
both (arms D and D0). So "the outlets are part of how the solve diverges, not why it does not
converge" no longer holds on that grid, and step 0's "one sweep repels" was measured under the
copy rule. Step 3 is built with fixed-flow outlets for every return and the hood; whether real
air converges on 80x30 and 200x75 under them is step 5's question. The flow is turbulent all the same, and k-epsilon
stays decided for the particles' mixing. ADR-004's "laminar flow" is the clean-room sense,
a unidirectional supply, not the Navier-Stokes one. The evidence, with the controls the probes
lack, is `docs/reports/product_case_reynolds.md`. Alex decided the same day to add a k-epsilon
turbulence model: ECR-002 (`docs/ECR/ECR-002-turbulence-model.md`) is the change request and
ADR-012 (`docs/ADR/ADR-012-turbulence-model.md`) its design, both accepted by Alex on
2026-10-04 with their decisions; ECR-002 fixes the outlets and probes convergence at a realistic
effective viscosity before anything is built (step 0), then measures it with the built code
before its first coupled solve, since the model's convergence is a hypothesis, not a given.
The product case, and with it Phase 3's last deliverable, waits for that change. The seven
transport gate rows stand: they were judged on prescribed or laminar face fields, and the scheme
does not change. A second finding of `docs/reports/product_case_reynolds.md`: one pressure
correction on the product mesh needs about a hundred and forty times the committed sweep cap at
the committed tolerance, growing as the square of the cells per side, so the pressure solve has
to change too (ADR-012, decision 5). That change is ECR-003
(`docs/ECR/ECR-003-pressure-solver.md`, ADR-013), accepted by Alex on 2026-10-06 after the
measurements of `docs/reports/pressure_solver_ecr003.md`: Jacobi-preconditioned conjugate
gradients in NumPy, stopping on the relative residual `pressure_rtol` (1e-8) or a rounding floor,
with the iteration cap reported. It closed on 2026-10-07. Step 1 replaced the solve (PR 62,
`docs/reports/ecr003_step1_cg.md`); step 2 retook the laminar baseline, on which VAL-001 and
VAL-002 pass as before, and Alex accepted its rows as ECR-002 criterion 1's baseline
(`docs/reports/ecr003_step2_baseline.md`); step 3 recorded the design as built. ECR-002 step 5,
which waited for it, can run.

Step 0 ran on 2026-10-04 on the coarse copy of the room, with a frozen eddy viscosity shaped
like the indoor zero-equation model's (`docs/reports/ecr002_step0_frozen_viscosity.md`). At that
model's own size, several times above what k-epsilon will produce, the room converges; scaled
into k-epsilon's range it does not with the solver's one momentum sweep per outer iteration, and
with ten sweeps it converges at the top of that range. There the steady solution is a fixed
point the one-sweep iteration repels and ten sweeps make stable (test 34). Whether ten sweeps do
the same in the middle and at the bottom of the range is prompt 34b's measurement. It ran on
2026-10-05: with ten sweeps the middle and the bottom of the range converge as the top does, so
the sweep aid holds across k-epsilon's range on the coarse room (the report, section 7).

`docs/PROJECT_PLAN.md` holds the phase detail, deliverables and validation gates.

## The engineering change, closed

ECR-001 replaced the collocated grid with Rhie-Chow interpolation by a staggered MAC
arrangement with non-uniform mesh support and QUICK advection. The change request holds the
decision, its amendments and its acceptance criteria:
`docs/ECR/ECR-001-solver-architecture-rebuild.md`. ADR-010 holds what was built, each decision
with the report that measured it, and a table of where the build departed from the plan:
`docs/ADR/ADR-010-staggered-grid-architecture.md`.

The rebuild ran in nine steps, each reviewed before it merged: the mesh, the staggered
layout, boundary conditions imposed directly on the staggered faces over one shared reading of
the configuration, the momentum predictor, the pressure correction, their integration as one
solver, VAL-001, VAL-002, and the records. The staggered solver was built beside the
collocated one, so both run from one commit and every comparison is a before-and-after on the
same tree. On a closed domain its pressure correction is a solvable
system, which the collocated one was not, because the collocated walls leak mass.

Four decisions the plan did not anticipate were made during the build, each recorded where
it was made. The pressure Jacobi sweep is weighted by two thirds, because the plain sweep has
an exact -1 eigenvalue on a closed domain and never converges there (REQ-S08, clarified; the
sweep itself was replaced by conjugate gradients on 2026-10-06, ECR-003 step 1, and REQ-S08
amended). The
validation cases stop by an `error_estimate` rule that bounds the iteration error and the mass
imbalance rather than the last velocity step, because the step rule left iteration error as
large as the discretization error and could not see a flux drift on the open channel (REQ-S01
and REQ-S04, clarified). The cavity is scored against Marchi, Suero and Araki (2009) rather
than Ghia et al. (1982), whose table carries an error of its own that sets a floor under a
correct scheme (REQ-S03, amended). And after step 8 the rule gained a fourth condition, the
second clause of acceptance criterion 6, which nothing had checked: the signed mass imbalance
summed over the domain, the net outflow, below the per-cell bound (REQ-S04, clarified again).
The cavity stops are unchanged. The channel stops later, with less iteration error left, and
there the condition is met at a zero crossing of a decaying oscillation of the net outflow, not
where the oscillation has settled: between crossings the outflow is well above the bound. Alex
accepted that as built on 2026-10-01: the returned field meets the criterion as written, and
the estimated-error condition bounds its accuracy. Harness rows now record the rule's version,
so the summary keeps the rule's versions apart (`docs/reports/stopping_rule_evidence.md`,
section 10). The oscillation turned out to be the weighted Jacobi correction's, which left
most of each outer iteration's imbalance in the faces: since ECR-003 replaced it with conjugate
gradients, the condition holds from the first outer iteration and the estimated iteration error
alone sets the stop on every case ECR-003 step 2 instrumented (`docs/reports/ecr003_step2_baseline.md`,
sections 6 and 10).

## What the diagnostics established

Three findings, each recorded with its measurements in the linked report.

The collocated ghost-cell wall treatment does not enforce zero normal mass flux, so mass
crosses the walls. In a closed domain this makes the pressure-correction system singular with
an incompatible right-hand side, which has no solution at all. Jacobi responds by drifting
uniformly, the velocity correction reads only gradients, and the drift is therefore
invisible. At convergence the pressure correction is a no-op and the domain carries a
uniform residual mass source. See `docs/reports/pressure_solver_probe.md`.

Neither inner solve governs the outer iteration count. Raising the pressure sweep cap changes
nothing. Raising the momentum sweeps buys a modest improvement that saturates quickly. What
remains belongs to the pressure-velocity coupling or to the iterate-change convergence
criterion, and is not yet identified. See `docs/reports/pressure_solver_probe.md` and
`docs/reports/momentum_sweep_probe.md`.

It was believed that the lid-driven cavity error diverges under grid refinement in the
v-component while the u-component converges, a directional defect tied to the wall
treatment above. That is false. The Ghia v reference the metric used from 2026-04-16 to
2026-09-22 was not Ghia's Table II and failed mass conservation along the centerline, so
every v error measured against it, including the series that opens ECR-001, measured the
distance from the wrong profile. Against the published table, now the reference
`ghia_1982_re100_r2`, the collocated v error falls under refinement as its u error does.
The wall leak above stands on its own measurement, which uses no reference data. See the
erratum in `docs/ECR/ECR-001-solver-architecture-rebuild.md`, section 12, and the r2 rows
in `benchmarks/results.jsonl`. Against the same table the staggered solver's v error is
below the collocated one's on the coarse grids but falls more slowly, and at 80x80 it is the
higher of the two. Measured against itself it converges at second order or better away from
the lid corners. Its slow approach to Ghia was mostly the metric's own sampling, half a cell
off the centerlines. From 2026-09-23 until step 8 the harness, the viewer and VAL-002 sampled
on the centerlines under a new metric name, `max_normalized_centerline_error_r2`, and the
stored rows keep the old one; the viewer still uses the r2 metric, as the collocated VAL-002
test did until its retirement. On the true centerlines, and on fields converged well past
the case's stopping tolerance, the staggered solution converges toward values up to about 1%
of the lid speed from Ghia's in the jet by the right wall, and refinement moves it away from
Ghia there.
That gap is Ghia's (INFERRED). Against an independent reference, Marchi, Suero and Araki
(2009), read from the paper's text layer and checked against its own published mass flow,
the extrapolated staggered solution agrees at all thirty of its points to a small fraction
of the gap, and Ghia's table differs from it by the gap. Under the r2 metric, against Ghia,
the staggered error series is not monotone, which is why criterion 3a moved to Marchi. The
collocated solver is not yet asymptotic on these grids. See
`docs/reports/cavity_self_convergence.md` and `docs/reports/cavity_reference_marchi.md`.

The inlet flux the collocated layer prescribes on VAL-001 is short of the exact value by
two rows of cells, because its edge map hands the corner ring cells to the top and bottom
walls, and the flux its converged field actually carries through the walls is a third,
independent measurement of the leak. The staggered layer's inlet flux is the exact sum over
domain faces. See `docs/reports/inlet_flux_comparison.md`.

Separately, a validation figure carried in the earlier session handoffs was checked against
the code and found never to have been true of any committed state. The requirement history in
`docs/archive/SYSTEM_2026-12-18.md` and the rationale in `docs/ADR/ADR-008-collocated-ghost-cell-walls.md` have
been corrected. That correction left REQ-S02's threshold at 2.5% and moved only its recorded
justification; ECR-001 step 9 then amended the threshold to 1% for the staggered solver
(`docs/archive/SYSTEM_2026-12-18.md`, section 2.1).

## Tooling

`scripts/self_convergence.py` measures the staggered solver's order on the cavity against
itself, with no reference, after a control on synthetic fields of known order; the collocated
orders it measured before the retirement are in its report. With `--extrapolate` it
extrapolates the staggered centerline profiles pointwise from the saved fields, after a
control of its own, where the observed order licenses it. With `--marchi` it sets the same
extrapolation against the independent reference `marchi_2009_re100`, which ECR-001
criteria 3 and 3a score against since the 2026-09-24 amendment, and which the VAL-002 metric
reads since step 8.

`scripts/stopping_probe.py` solves both validation cases far past their tolerance with the
pressure correction observed, and measures the iteration error each tolerance leaves, its
estimate from the residual's own rate, and the per-cell mass imbalance. With `--verify-rule`
it solves the same cases under the `error_estimate` rule and reads each stop against them.

`scripts/val001_order.py` measures VAL-001's order under uniform refinement on the staggered
solver, with no reference, after a control on synthetic fields of known order, and reports the
orders against the parabola beside it.

`scripts/gen_system_map.py` reads the source tree's modules and imports by AST parsing, never
by importing, for the system model's tool, which renders the components view from it; since
prompt 119 it writes nothing, and its `--check` is the model tool's `views --check`, which CI
runs, so a change under `src/` that leaves the views stale fails the build. Ported from the Agora project; the fork point is
recorded in its docstring.

`scripts/benchmark.py` appends one record per solver run to `benchmarks/results.jsonl`,
append-only and never rewritten. Each record carries accuracy against a named reference, work
in hardware-independent cell updates, wall time, and a trajectory of error against cumulative
work sampled during the solve. The three axes are separate on purpose: the rebuild changes
accuracy, the linear solver choice changes work, and a GPU port changes throughput, and a
record of wall time alone could not attribute an improvement to any of them.

`scripts/view_field.py` renders streamlines, pressure and the cavity centerline profiles
against the Ghia reference. A development instrument for reading the field during the
rebuild, not a deliverable; Phase 7 owns presentation-quality output.

`validation/` holds the case configurations, reference data and error metrics, imported by
both the test suite and the harness so the two cannot measure different things. Case
parameters live in committed YAML under `configs/`.

## Conventions

Feature branches off main, one pull request per reviewable increment, rebase and merge.
Every pull request runs ruff and the test suite (`.github/workflows/ci.yml`). Review and
test happen before the pull request, each in a fresh Claude Code session:
`/cfd-review NN` and `/cfd-test NN`, tracked in `.claude/commands/`, write
`docs/prompts/review-NN.md` and `test-NN.md`. A builder-fix pass follows if they find
defects. A round that finds at least as many findings as the one before it stops for a
decision, and prospective findings go to a GitHub issue. The reports are posted on the
pull request as its record. Both commands apply `docs/REVIEW_POLICY.md`. The review
Action that ran once on each pull request was removed on 2026-09-23: on its last three
pull requests it ran for about a minute and never reached its review stage. The
hand-rolled pipeline before it was removed on 2026-09-21. Task prompts live in
`docs/prompts/` and are not tracked. Reports live in `docs/reports/` and are.

Measured values belong in the file the instrument wrote. A document may state what a
measurement showed; it should not restate the measurement.

## Next

Phase 3, the transport solver. The collocated solver was retired on 2026-10-02 (PR 29), and
the design is written and decided: `docs/ADR/ADR-011-transport-solver-architecture.md`,
Accepted at merge (PR 30), is what every Phase 3 module is built from. It answers the three
questions ADR-010 left to Phase 3. The transport solver reads the staggered face velocities,
which the NS solver will expose under REQ-S13; the per-cell imbalance bound becomes a drift
rate of a uniform haze, tested as VAL-012 under REQ-T11; the product mesh is still to be
measured before it is chosen.

Alex decided the design's three open questions on 2026-10-03, with seven further points its
review and test raised; the ten decisions are listed at the top of ADR-011. The face scheme is
QUICK bounded by the UMIST limiter under forward Euler at a Courant number of at most 1/2, so
the field is non-negative and bounded (REQ-T12, new). VAL-004 has two rows, an oblique channel
pulse and a rotating puff, with thresholds set from prototype measurements at the product
case's Courant number of 0.1. The supply is clean by default and particles enter as sources
through the solver's new `sources` argument. The sealed-box case VAL-014 guards the settling
and deposition composition, after the test found settling counted twice on obstacle tops in the
proposed text.

The first build (PR 31) laid what the solver stands on, in the order the design gives them:
`StaggeredSolver.face_velocities`, the read-only faces continuity was enforced on (REQ-S13,
re-measured on VAL-001 40x20 from the faces alone); the `transport` configuration section and
the three segment keys, with the product supply marked `hepa_filtered`; and
`src/boundary_concentration.py`, which derives every face's scalar condition from the same
call the velocity layer makes, `BoundaryRegistry.coverage_along` on the coordinates and SOLID
mask `staggered.edge_cell_inputs` derives once, so neither layer decides coverage or its inputs
on its own; a test checks the two layers' inlet sets are equal on every committed configuration
and on two with an obstacle on an edge under an inlet. The fix pass on review 31 and test 31
added three load rules Alex decided on 2026-10-03: unknown segment keys, overlapping segments
on one edge, and a concentration on a zero-normal inlet (a lid, a wall to the scalar layer)
each fail the load.

The second build (PR 32) is `src/solver_transport.py` and the seven Phase 3 test files, each
from the ADR's sections: QUICK's face value bounded by the UMIST limiter under forward Euler
at the configured Courant number, implicit diffusion and deposition by Jacobi, settling on the
interior faces only, sources, one budget per class written by the solver alone, and the
field-history writer for Phase 7. Before any gate test was written the real solver was run on
VAL-004's two rows against the prototype that set their thresholds, and reproduced its figures
to four figures (`results/builder32/item0.md`, untracked). Every gate row then passed at its
criterion, with the measured value beside it in `docs/PROJECT_PLAN.md`: the diffusion error is
a fifth of the criterion at a step where the time error is below the spatial one, the two pulses
keep 82% and 75% of their peak with no cell below zero, the uniform haze drifts at 0.15 of the
bound REQ-T11 states, the Smith-Hutton front stays inside its inlet's bounds at every step over
20 s, the budget closes to rounding on a random face field and on the VAL-001 faces, and the
sealed box deposits exactly `v_s C_0 W T`. The build found one error in the design: ADR-011 H's
doubled-floor control for VAL-014 cannot double the deposit under the implicit sink the ADR
itself chooses, because the floor row is then no longer stationary and the deposit is set by the
settling supply from above. Alex dropped the clause on 2026-10-03 (ADR-011 H as amended); the
composition it was meant to guard is guarded by planting the settling increment on the floor face
instead, which fails the exact line by half. The fix pass on review 32 and test 32 added the
tests five documented solver behaviours lacked, refused NaN and bool inputs before any
arithmetic, and moved VAL-003's gate step to where the measured error split puts the time error
below the spatial one. Both of the items that were next are done: the product configuration moved to
`error_estimate` in ECR-002 step 8 (prompt 56), and the Phase 3 gate report with ADR-011's
planned-against-built table was written in prompt 58.

The product case now waits for ECR-002. Before ADR-012 named a turbulent validation case, the
Annex 20 benchmark's data were checked against the property they cannot fake: in a flat room
every vertical section carries the inlet's flow. The measured middle plane carries about the
inlet's flow at the first section and six tenths of it at the second, while the measured plane
near the side wall carries a tenth more than all of it there; that the model room was
three-dimensional there is inferred from the two planes and the specification's hot-wire profiles
(the report, section 6). The design scores the room where that does not bite, against the one
published standard k-epsilon prediction on the same lines, its threshold left to Alex; the
backward-facing step joins the validation, its threshold also OPEN for want of a sourced range.
The premise review of ECR-002 and ADR-012 and `/cfd-test 33` ran, the fix pass of prompt 33b
answered them, and `/cfd-test 33b`'s findings, all in the text, were applied directly. Alex took
the design's decisions and accepted the request on 2026-10-04. Step 0, the risk-retirement
probe, ran the same day, and its pull request carries ECR-002's requirement and scope text into
`docs/archive/SYSTEM_2026-12-18.md`. Section 7 of its report (prompt 34b) found ten momentum sweeps converge the
room across k-epsilon's range. Step 1, k and eps on a prescribed face field, is built on
`feature/ecr002-k-epsilon-scalar` (prompt 35): the transport scheme shared through
`src/scalar_scheme.py` with the transport gate unchanged to the bit, the `turbulence`
configuration section, and `src/turbulence.py` for both variants, VAL-015 passing
(`docs/PROJECT_PLAN.md`). Review 35 and test 35 found its tests one-directional and
`nu_t` unchecked; the fix pass of prompt 35b answered them, and step 1 is on main (023b8f6).

ECR-003, the pressure solve, was measured (prompt 36: the systems the product room builds are
symmetric and positive definite; weighted Jacobi needs orders of magnitude more sweeps per
correction on the product mesh to reach a far looser level than conjugate gradients reach at the
default, `docs/reports/pressure_solver_ecr003.md` section 7; the outer loop needs a tight
correction, not a loose one, for the stopping rule's continuity where the outlets hold a
standing imbalance), premise-reviewed and
tested (36, 36b), and accepted by Alex on 2026-10-06 with ADR-013's six decisions. Step 1
(prompt 37, `feature/ecr003-pressure-cg`) replaces the weighted sweep in `src/pressure.py` by
Jacobi-preconditioned CG with the stop, the floor, the true-residual check, the reported cap and
the closed-domain projection ADR-013 states; `pressure_rtol` replaces `pressure_tol`, which the
loader refuses; a capped correction cannot stop a velocity_step solve; the harness label is
`staggered-cg` and every saved solve carries the solver's identity. Before the solve was wired in,
the built loop reproduced the report's probe on the three recaptured 200x75 systems bit for bit,
and with it wired in the report's two measured rooms stop at the report's outer counts exactly
(`docs/reports/ecr003_step1_cg.md`). Review 37 and test 37 found one saved truth read without the
solver's identity and two reuses their tests could not see; the fix pass of prompt 37b reads
every saved truth through the identity check, defines the method label once beside the solver's
version, refuses an open domain with a region no outlet reaches, and counts the work in operator
products. Step 1 merged as PR 62 on 2026-10-07, after VAL-012's lower clause moved to a planted
field the same day because the solver's faces now balance to rounding. Step 2 (prompt 38) retook the
laminar baseline under `staggered-cg`: VAL-001 and VAL-002 pass with the Jacobi values to three
figures, every case stops by the rule with no capped correction, and the transport gate passes.
The channel cases stop in far fewer outer iterations, which stopped the step against a
prediction that assumed each Jacobi correction delivered its tolerance; it delivered almost
nothing late in a solve, so the channel's continuity conditions had waited on the outer
iteration. Alex accepted the rows on 2026-10-07, and step 3 closed the request: ADR-013 as
built, with a table of planned against built. The orders of convergence on record were measured
under Jacobi and are not retaken; the field differences bound how far they could move (the
gate rows in `docs/PROJECT_PLAN.md`). On the 80x80 cavity no cost difference between CG and Jacobi is resolved against the spread
between identical runs (the report, section 5). Found on the way: on meshes above about 10,000 cells, the product's among them,
OpenBLAS's default threads make each CG correction several times slower than the one-thread
timing ECR-003's cost criterion was met with (`docs/reports/ecr003_step2_baseline.md`, section
11). Alex decided on 2026-10-07 that the code sets one thread, and the cleanup pull request built
it: the CG solve runs under a BLAS limit of one thread (`PRESSURE_BLAS_THREADS` in
`src/pressure.py`), the measurement is `docs/reports/blas_threads.md`, and the cost criterion now
holds under the default environment. ECR-002 step 2, the turbulent diffusivity in the transport
solver (REQ-T13), is built on `feature/ecr002-transport-coupling` and waits for review and test;
the tests are named in `docs/archive/SYSTEM_2026-12-18.md`. ECR-002 step 3, the outlets, is built on
`feature/ecr002-fixed-flow-outlets` and waits for review and test: the returns and the hood are
fixed-flow outlets, the product room has no pressure outlet, and its pressure no longer drifts
(issue 61). ECR-002 step 4, momentum with a viscosity field, is built on
`feature/ecr002-viscosity-field` and waits for review and test: the face rule, the stress source,
the wall-function hook, the sweep count and a prescribed eddy viscosity through the solver, with
the laminar validation results bitwise; the obstacle faces now have the domain edge's wall
stencil, which changes the laminar product room (it converges at more outer iterations).
ECR-002 step 5, the convergence measurement, is on `docs/ecr002-step5-convergence`
(`docs/reports/ecr002_step5_convergence.md`): one momentum sweep converges nothing on 80x30 or
200x75; ten sweeps converge the uniform top of k-epsilon's range on 200x75 (2,329 outer
iterations) and nothing else there, and nothing below about 5e-4 m^2/s on 80x30 at any sweep
count measured; the step 4 corner rule decides the middle row on 80x30; `pressure_rtol` 1e-4
reproduces 1e-8; the bounded rows neither converge nor grow, wandering without a clean period,
located on 80x30 in the column between the door wall and the server rack. Alex decided on
2026-10-09: ten sweeps, a looser pressure tolerance and a larger cap for the product room in step
8, the corner rule kept, and the coupled solve built first with no aid (ADR-012 D's note).
ECR-002 step 6, the coupled solve, is merged: the scalable wall functions, the k and eps step inside the outer iteration, and a fifth
stopping condition that refuses to stop while the eddy viscosity moves, with the laminar
validation results bitwise. Plane Couette flow (VAL-016) passes as Alex split it: the code
reproduces its own one-dimensional limit, and the model's core k has the property the design
expects, while the two-dimensional strain beside a wall overstates the turbulence there on every
grid, a known limitation (ADR-012 C). The coupled iteration cycles at the pseudo-time step's
upper bound and converges below it. The product room under the model was measured in prompts 46
and 47 (`docs/reports/ecr002_step6_product_coupled.md`, `docs/reports/ecr002_step6_comparative.md`):
the coarse-grid cycle of the standard variant accompanies the limited face value of k and eps
(its branch switching; cause not shown), and
160x60 and 320x120 represent every stated position of the room exactly. Alex decided on
2026-10-10 that k and eps are advected by upwind (a turbulence key, upwind by default) and that the
product grid is 320x120 with 160x60 its check. Prompt 48 built the key on
`feature/ecr002-turbulence-advection` (`docs/reports/ecr002_step6_variants.md`): the standard
variant converges on both exact grids, bit for bit prompt 47's upwind runs, and RNG converges on
neither, so the comparison between the variants has no pair and the product runs the standard
variant alone until VAL-020 decides between them; prompt 48 is merged (PR 75), and Alex decided
on 2026-10-11 that the product runs the standard variant until VAL-020 (ADR-012 decision 2).
ECR-002 step 7's first case, VAL-017, the Annex 20 room, is built and measured on
`feature/ecr002-val017-annex20` (`docs/reports/ecr002_val017_annex20.md`): the case, its loader,
the measurements and Rong and Nielsen's (2008) digitized standard k-epsilon line with their
provenance, four standard runs (both advection schemes, both grids) and one RNG run. The two
schemes differ by a fraction of the model's own distance from the data, so by the outcome
written with the predictions upwind stands for rooms (the report's section 7 question 1 asks
whether VAL-019 needs the pair as well); on the scored lines the solver sits nearer the data than the published prediction; the
floor line's departure is the model's. No standard row stops by the rule: condition (e) is
scaled by the inlet's eddy viscosity, about twice nu on this case while the room makes several
hundred nu. Prompt 49 is merged (PR 76). Alex decided on 2026-10-11 the VAL-017 allowance (the
RMS on x = H and on the ceiling jet no larger than Rong and Nielsen's published RMS), that the
run becomes a harness row, and that (e)'s scale is the molecular viscosity plus the median eddy
viscosity of the FLUID cells, per outer iteration (ADR-012 decision 6 and section E, amended;
rule version 5). Prompt 50 built them on `feature/ecr002-rule-e-scale`
(`docs/reports/ecr002_rule_e_scale.md`): laminar stops are bit for bit unchanged; the Annex 20
row `val017_216x72` stops by the rule under its file's k and eps tolerance and passes both scored
lines; the product rows still stop, a little sooner, with fields unchanged to a few billionths.
The run also showed that report 49's "floor" of the eddy-viscosity step was a pause at its
cap, not the k and eps tolerance, so no tighter tolerance is needed on that case. CI now runs the
suite once. Prompt 50 is merged (PR 77).
Prompt 51 (`feature/turbulence-cg-solve`, `docs/reports/turbulence_cg_solve.md`) solves k and
eps by conjugate gradients. Its first pass stopped on a positivity error: on a frozen-strain test
whose k system passed double precision's conditioning, a capped CG iterate went negative. Alex
decided the same day that a CG solve reaching its cap, or ending with a value at or below zero,
falls back to Jacobi from the explicit field. Built so, the laminar results and the Jacobi path
are bit for bit main's, the Annex 20 and product rows stop where main's do with no fallback, and
the k and eps solves take a fraction of their Jacobi iterations; the Annex 20 row's time per
outer iteration falls by less than the 40% predicted. The harness's stage times show why: the
pressure correction was already the larger stage on main, and is now most of the run. Next:
review and test 51, then Alex's question in that report's section 8 (whether the next pass
takes the CG loop or the pressure correction's successor), then VAL-019. Prompt 51 is merged
(PR 78).
Prompt 52 (`feature/ecr002-val019-backstep`, `docs/reports/ecr002_val019_backstep.md`) builds and
measures VAL-019, the backward-facing step of Driver and Seegmiller as the NASA Turbulence
Modeling Resource poses it: the data committed with its provenance, the upstream channel's length
set by a precursor run (114 H), three grids with the step's corner on grid lines, the harness row
reported and not scored. The standard model with wall functions reattaches 22% short of the
measured length on the medium grid, shorter than a published low-Reynolds k-epsilon, with the
profiles above the step's top within 0.05 U_ref; the two k and eps advection schemes agree; the
medium grid cycles at the reattachment cell instead of stopping by the rule; RNG diverges at the
pressure outlet. The allowance, the grid (the committed mesh cannot cluster toward the step) and
the stop on a bounded cycle are the report's questions for Alex.
Prompt 53 (`docs/reports/pressure_multigrid.md`) built ADR-013's named successor, which Alex
decided on 2026-10-14 to take before VAL-020 and the product on 320x120: additive-correction
multigrid preconditioning the same conjugate gradient loop, NumPy only. Under it every whole
run measured stops where its Jacobi record stops, with the same answers to far inside the
tolerances; the pressure correction falls from most of each turbulent run to under half of it,
and the step's medium grid runs several times faster per outer iteration. The gain per
correction falls short of the prediction on the Annex 20 room, the setup is a larger share than
predicted on small systems, and a cycle costs more than its arithmetic because of NumPy's
per-call cost on the coarse levels, which Phase 6 removes. Prompt 54
(`feature/multigrid-default`, `docs/reports/multigrid_default.md`) made `multigrid` the default
`pressure_preconditioner` on Alex's decision of the same day, with the smoother weight fixed at
2/3 on every level (every level's operator is weakly diagonally dominant, so no estimate is
needed). `jacobi` stays selectable, for parity work and the Phase 6 port, and is bitwise the
loop every earlier result came from. The default changes every iterate, so the solver version
is 3, the harness label is `staggered-mgcg` and the laminar face hashes were retaken once
(REQ-S16 holds both sets).
Prompt 55 (`feature/ecr002-val020-impinging-jet`, `docs/reports/ecr002_val020_impinging_jet.md`,
merged as PR 82) measured VAL-020, the plane impinging jet: no run stops by the rule (a cycle
beside the outlets), the standard model's centreline within 0.10 to 0.13 V0 of the data with a
long potential core, its stagnation k 1.26 to 1.35 times the PIV estimate where RNG's is within
1%. Alex decided on 2026-10-15 (prompt 56) that the product runs the standard variant and
VAL-018's variant clause is closed, that VAL-019 and VAL-020 are report-only rows (status
REPORTED), and that the product's configuration moves into `configs/clean_room_default.yaml`.
VAL-021's feasibility item (prompt 57, merged as PR 84) found no case that fits (Murakami's
data are factor-of-two contour bands from 3D square-nozzle rooms; Zhang and Chen's own are
non-isothermal; Lai and Chen has no measured data); recommended closed as a documented gap,
and closed so by Alex on 2026-10-15 (prompt 58): the transport's turbulent spreading stays
unvalidated against measurement, a stated limit revisited with 3D in Phase 6.
Prompt 56 (`feature/ecr002-step8-product`, `docs/reports/ecr002_step8_product.md`) is ECR-002
step 8: the default file is the product configuration (320x120, the k-epsilon section,
`error_estimate`, the step 8 solver keys), the harness has a `product` family and the row
`val018_320x120`, and two layouts stand beside the default (return 3 closed; the supply over the
left half of the ceiling). The room as it is and the closed-return layout stop by the rule on
both exact grids; the half-supply layout stops within the file's cap on neither, and stopped by
the rule with the cap raised 8% on 320x120. The score the orchestrator fixed before the runs
(deposition on the process tops) ranks the half-supply layout best and the room as it is worst
in every ordering, on both grids and at Sc_t 0.2, 0.7 and 1.3, with margins several times the
numerical changes, and the hotspots sit on the same segments throughout: the ranking is stable,
which criterion 10 asks, and the predicted order failed, because the score rewards the layout
that carries the litho-top emission across the room to the hood past the hood entry. Whether a
score that counts the sensors is the product's, and how L2's convergence is read, are the
report's questions for the gate report. Review and test 56 come before the pull request.
ECR-002 closed on 2026-10-15 at step 9 (prompt 58, branch `phase3/gate-report`): ADR-012 is
Accepted (built) with its planned-against-built table, the request's closing note lists each
criterion's outcome by reference, and criterion 10's comparative claim is stated per metric in
the Phase 3 gate report.

Deferred findings from earlier pull requests were open as GitHub issues, and every open one now
has a disposition. The cleanup pull request (branch `fix/deferred-findings-cleanup`) closes issues
33, 36, 40, 42, 45, 47, 51 and 63 and takes the small items of issue 53. Still open: issue 53's
D3 and D4, answered in the Phase 3 gate report with a recommendation to close both (2026-10-16); issue 58, which step 6 was to decide and did not
(no k or eps solve reached its cap in any step 6 run; the decision stays open; since prompt 51
`max_iter` counts CG iterations, and a capped CG solve falls back to Jacobi from the explicit
field and returns, with a warning, as before; no row of that report reached the cap); and
issue 61, the outlet finding, which closes with ECR-002 step 3. Issue 38's last item, the
solver-key list held once, was done in ECR-003 step 1's pull request, which closed it.

With the review Action removed, its repository secret and the GitHub App it used are
still installed. Removing them is Alex's, after merge.

## Open questions

Step 0's question is answered (step 0's outcome B, then section 7's outcome A,
`docs/reports/ecr002_step0_frozen_viscosity.md`): on the coarse room ten momentum sweeps per outer iteration converge the room across
k-epsilon's range, where one sweep does not. The configurable momentum sweep count
(`solver.momentum_sweeps`, default 1, so the laminar results stay bitwise) is built with step 4's
viscosity field and used from step 5 on. Step 1 settled RNG's C_mu at 0.0845 (Alex, 2026-10-05) and found that a
wall cell's held eps must follow k, so step 6 rebuilds the wall conditions every outer
iteration (`docs/archive/SYSTEM_2026-12-18.md`, the turbulence.py contract). ECR-002's requirement and scope text entered `docs/archive/SYSTEM_2026-12-18.md` in step 0's pull
request, since that edit moves the requirement register `tests/test_system_map.py` pins. The
Annex 20 and backward-facing step thresholds stay OPEN by decision until the first coupled
results exist.

Closed 2026-10-03: the three questions ADR-011 left open, the face concentration scheme and
with it positivity, a number for VAL-004's "shape preserved", and the HEPA supply
concentration with or without recirculation. Alex decided on 2026-10-03: a limited QUICK under
forward Euler at Courant number at most 1/2, with positivity a requirement (REQ-T12); measured
thresholds for VAL-004 in two rows; a clean supply with no recirculation and sources as the
entry path. The decisions, with the alternatives rejected, are listed at the top of the ADR.

Whether the cavity centerline metrics should keep the wall-adjacent ring rows. They drop
them today. At 20x20 that moves the Marchi u value; at 80x80, where criterion 3 is judged, it
does not, and no recorded verdict changes. GitHub issue 42 has the measurements and three
options; two of them need a new metric name, and the one that waited on the retirement
decision has been open to choose since 2026-10-02.

What sets the outer iteration count once the pressure correction is active rather than inert.
Asked of the collocated solver and not pursued there, because the rebuild changed that regime
in kind. Open on the staggered solver, with no dedicated probe. What its records show: under
the weighted Jacobi correction the channel's count was set by the net outflow's oscillation and
the cavity's by the per-cell imbalance at 20x20 and 40x40 and the estimated iteration error at
80x80 (`docs/reports/stopping_rule_evidence.md`, section 10). Since ECR-003 (2026-10-07) the
estimated iteration error sets the stop on the 80x40 channels and the three cavities, the
continuity conditions holding from the first outer iteration (`docs/reports/ecr003_step2_baseline.md`, sections 6 and 10). The
harness records the outer count on every run.

An outer iteration that adapts rather than overshoots, a Phase 3 design question recorded
2026-10-01. On the open channel the net mass outflow decays as an oscillation about zero, an
underdamped mode of the outer loop under fixed under-relaxation, and that is why the stopping
rule's domain-sum condition is met at a zero crossing (`docs/reports/stopping_rule_evidence.md`,
section 10). Alex's stated direction is an adaptive iteration that does not overshoot. There
are two candidate fixes: an outflow correction that removes the net-outflow mode, or
under-relaxation that adapts to the damping the solver observes. Nothing is built yet.
Deferred on 2026-10-02 to a later efficiency and clean-up pass; it is not Phase 3 work. Since
2026-10-07 the oscillation is known to have been the weighted Jacobi correction's, and under
ECR-003's conjugate gradients it is gone on the validation channels; the pass is now listed in
`docs/PROJECT_PLAN.md` with this question beside a second candidate, a pressure tolerance loose
early and tight near the stop.

Closed 2026-10-01: whether the domain-sum condition should hold over a window, or bound the
oscillation's envelope, rather than be met at a zero crossing. It should not. Alex and the
orchestrator accepted it as built: the returned field meets ECR-001 criterion 6 as written,
and the estimated-error condition bounds its accuracy. Section 10 of the evidence report
records the envelope it leaves.

Closed 2026-09-22: how REQ-S08 should be amended. It was clarified, not amended. Weighted
Jacobi with w = 2/3 keeps the data-parallel per-cell update and maps the closed-domain
system's exact -1 eigenvalue to -1/3, and the closed cavity now converges. The rationale
is recorded in the requirement in `docs/archive/SYSTEM_2026-12-18.md`; the evidence is in
`docs/reports/pressure_correction_step5.md`, sections 3 and 5. Superseded 2026-10-06: REQ-S08
is amended to conjugate gradients (ECR-003, ADR-013), and the weight is history.

Closed 2026-09-25: whether VAL-002 can return to the full grid in CI once the rebuild lands.
It does not need to. CI runs the staggered VAL-002 on the case file's 40x40 in about a minute,
below 2% in both components; ECR-001 criterion 3's 80x80 needs more than six minutes and is
judged from a harness row and the step 8 report, not in CI.

Closed 2026-09-24: whether the stopping rule needs a continuity term. It does.
`docs/reports/stopping_rule_evidence.md` found that the committed tolerance leaves iteration
error as large as the discretization error on the finer grids, that an estimate from the
residual's own rate tracks that error while the iteration is geometric, and that on the
open channel the error left once the pressure solve falls to a sweep or two per outer
iteration is a flux drift that only the mass imbalance shows. On that evidence Alex decided
on a rule with two conditions and no pass at the cap: the estimated iteration error over a
physical velocity scale, and the worst per-cell mass imbalance, each below its own
tolerance. The review of the first build added a third, the summed imbalance over the
through-flow: the per-cell bound alone lets the flux drift grow with the cells upstream,
which the continuity condition was chosen to prevent. It is `error_estimate` in
`src/stopping.py`, opt-in, with the velocity-step rule the default; REQ-S01 and REQ-S04 are
clarified for it, not amended, and the validation cases switch to it in step 7. Section 9 of
the report checks that it stops where it should.

Closed 2026-09-22: what the VAL-002 v-component findings become against the published
Ghia table. The v reference was replaced by Table II as `ghia_1982_re100_r2`; the
collocated v error falls under refinement, and the v refinement argument in ECR-001 does
not hold. See the ECR-001 erratum, section 12.

Closed 2026-09-23: why the staggered solver's cavity error falls slowly toward Ghia.
Not the scheme: against itself it converges at second order or better away from the lid
corners. The metric's half-cell offset accounted for most of the slope, and is closed: the
metric now samples on the centerlines. On fields converged to 1e-9 the converged staggered
solution approaches values up to about 1% of the lid speed from Ghia's in the jet by the
right wall (`docs/reports/cavity_self_convergence.md`, section 9.3). That remaining gap is
Ghia's (INFERRED). At every one of the thirty points of Marchi, Suero and Araki (2009),
the solution's extrapolated values lie a small fraction of the gap from theirs, and Ghia's
table differs from theirs by the gap, with or without the solver's field used to compare
them
(`docs/reports/cavity_reference_marchi.md`).

Closed 2026-09-24: which reference ECR-001 criterion 3a and VAL-002 score the cavity
against. Alex decided on `marchi_2009_re100`, with `ghia_1982_re100_r2` reported beside it
and no threshold. Against Ghia, a correctly converging scheme meets a floor set by Ghia's
own error in the jet, below VAL-002's threshold but enough to make the error series rise
under refinement, which criterion 3a forbids (`docs/reports/cavity_reference_marchi.md`,
section 5). The decision is an amendment under criteria 3 and 3a in ECR-001 section 9. The
metric and the VAL-002 test moved to Marchi in step 8.

Closed 2026-09-24: which mesh quantity ECR-001 acceptance criterion 2 fixes. At a given
cell count the geometric ratio and the wall spacing determine each other, so the criterion
could not hold both. Alex fixed the wall spacing and derives the ratio from it: the stricter
test of the stretched stencils, and the quantity Phase 3 deposition depends on. The decision
is an amendment under criterion 2 in ECR-001 section 9.

## Superseded

The session handoff documents held outside this repository are historical records of
individual working sessions. This file supersedes them. At least one contains a validation
figure since shown to be false, so prefer the reports and the results file over any figure
quoted in them.
