# Phase 7 step 1: the animated visualizations

**Date:** 2026-12-10
**Prompt:** 109, and its round 1, 109b (branch `phase7/visualize`)
**Built:** `scripts/visual_frames.py` (the data side), `scripts/visualize.py` (the drawing),
`configs/display/visualize.yaml` (the settings), `tests/test_visualize.py`, the five videos (in
`results/builder109/videos/`, not committed) and `docs/reports/phase7_deposition.png`. Nothing
under `src/` or `core/` changed.

## What is shown and why

A director-level reader should see in fifteen seconds where contamination goes after an event,
and that the four configured sensors miss it while the four searched ones catch it. Each video
shows the room at its 8 by 3 proportion with:

- **One channel in the air:** every particle at or above 0.5 um, over its ISO 14644-1 Class 5
  limit, the quantity the monitor alarms on. The classes and the limit are the run's own
  (`SimConfig.channel_classes`, `class_thresholds`), and the sum is the monitor's
  `channel_sum`, so the line drawn at 1 is the alarm's boundary and a sensor lights exactly when
  that line crosses its cell. Size is not shown in the air, where the 0.1 and 5 um fields scaled
  by what was released correlate above 0.999 (prompt 109, fact 1); it is shown in what deposits,
  in the separate figure below.
- **One logarithmic scale for all five scenarios,** 0.01 to 1000 times the limit, a perceptually
  uniform map from light to dark, the air below the range drawn white. The limit's line is
  masked at the equipment, so it is never traced along a face the contamination touches.
- **The moving air** (109b, Alex, 2026-12-10): short fading trails of tracers carried by the
  flow, dark grey on clear air and white inside the plume, under the limit's line, the sensors
  and the labels. A tracer moves at the local air velocity times the playback speed, the clock
  the plume runs on, so the air is never shown slower than the plume it carries. The velocity is
  the stored face velocities (REQ-S13), linear between a cell's two faces in each direction,
  which is what carried the particles and is zero through an equipment face, stepped by the
  midpoint rule in steps of at most 0.02 s of simulated time. Tracers are seeded uniformly by
  area over the room's air, live 1.2 s of video, fading in and out, and are reseeded then or
  when they leave the room or meet a solid, so the density stays even and the dead zones keep
  theirs; the generator's seed is fixed, so a video is reproducible.
- **The flow state in force** at a tracer's simulated time. An interval is [start, end), the
  scenario's rule. At the door's and the seal's edges the air's velocity changes at once: the
  model takes each flow state as steady (ADR-014 decision 2), so the jump is the model's, not a
  transient of the room. The tracers read the state at their own time on the playback clock,
  while the field shown is the latest stored frame at or before it, so across an edge the air
  changes up to one stored step (0.36 s at most) before the printed time passes the edge.
- **Both layouts:** configured circles and searched squares, on filled blue and off hollow, so
  the state reads without colour. The searched layout is table L1's product layout, chosen on
  these same four release events, and every release frame says so; the clean-out's frame says
  the layout was chosen to detect releases, not to declare the room clean.
- **A strip under the room,** a row per layout: its status (no alarm, or the first alarm after
  the onset from the step-resolved `/arrival/` map; for the clean-out, how many sensors are on,
  then when the last went off), its sensors' on spans up to the frame shown, and the event's span
  shaded.
- **The share of the room's air above the limit,** on every frame. In the clean-out it shows
  both layouts all off while part of the room is still above the limit at the run's end
  (prompt 109, fact 3). When the room is clean is an open question (`docs/PROJECT_PLAN.md`,
  Deferred); the frames state it and do not answer it.

Playback runs on a uniform clock from 2 s before the onset, at 60 frames per second, and each
video frame shows the latest stored frame at or before its instant with that frame's own time;
the field is not interpolated. Alex accepted the five stills on 2026-12-10. In 109b the speeds
are three quarters of 109's (Alex, 2026-12-10, who found the trails a little fast): the door at
3 times real time, the dust, the breach and the seal at 6, the clean-out at 12. The whole video
slows, not the trails alone, for the reason above. At 30 frames per second the median tracer
would move twice as far between frames, and at 12 times the eye would no longer follow one.

## The arrowhead defect (109b)

109's frames drew faint streamlines of each flow state and hid the state not in force. The
arrowheads were not hidden. `StreamplotSet.arrows` is a collection matplotlib builds and never
adds to the axes; the arrowheads on the picture are patches of their own. Setting that
collection's visibility and alpha reached none of them, so the door's and the seal's videos
drew the arrowheads of both flow states on every frame, at full strength. The orchestrator
measured it on the door's run: 135 arrowheads on the axes and 135 visible at 9, 12 and 30 s,
where one state has 67 and the other 68; at 9 s, with the door shut, hiding the open door's
arrowheads changes 1,196 pixels.

Three checks missed it. The branch's test read `lines.get_visible()`, a flag on an artist,
not the picture. The review read three decoded frames, the door's at 12.3 s among them, and the
orchestrator's check read frames too; an arrowhead does not say which state drew it, and no
check counted the artists the axes held. The static streamlines are gone,
and the defect with them. The lesson is carried in the tests: a test that a picture shows the
right thing reads its pixels or the artists the axes actually hold
(`TestDrawing.test_the_room_holds_trails_and_no_streamline` counts arrowhead patches and line
collections on the figure; `test_the_picture_differs_between_two_flow_states` compares
pixels).

## The control table

Generated from the data side by `python scripts/visualize.py table`; `--check
docs/reports/phase7_visualize.md` regenerates it and compares it with the block below.

<!-- visualize table begin -->
| Scenario | First alarm, configured | First alarm, searched, 0.5 um channel (s) | Frames each searched sensor is on | Deposited share, 0.1 um | Deposited share, 5 um |
|---|---|---|---|---|---|
| door | never | 0.099 | 114, 19, 0, 0 | 1.008e-5 | 3.450e-3 |
| dust | never | 0.145 | 0, 0, 86, 88 | 6.741e-5 | 2.791e-2 |
| breach | never | 2.547 | 0, 0, 179, 181 | 1.508e-5 | 4.250e-3 |
| seal | never | 0.643 | 151, 0, 0, 0 | 3.636e-5 | 1.676e-2 |
| clean | none printed | none printed | 320, 292, 21, 24 | 2.623e-5 | 4.134e-3 |

The clean scenario's configured sensors are on for 85, 4, 5 and 10 frames.
Over all 20 units (release event and channel), the searched layout's worst first alarm is 2.5616 s.
<!-- visualize table end -->

The orchestrator's reference, made with h5py and NumPy alone
(`results/orchestrator/phase7_survey/reference109.py`), agrees with every cell but two, both in
the seal row's deposited shares:

| Cell | This table | Reference table | Full value here | Reference's own 5-figure value |
|---|---|---|---|---|
| seal, 0.1 um | 3.636e-5 | 3.637e-5 | 3.63649979e-05 | 3.6365e-05 |
| seal, 5 um | 1.676e-2 | 1.677e-2 | 1.67645391e-02 | 1.6765e-02 |

The two routes agree to five figures; the reference's four-figure values are its five-figure
ones rounded again, half up. Neither side was adjusted.

## Tests

`tests/test_visualize.py` runs on small 80x30 run files written in `tmp_path`. Each defect the
prompt names was planted in a scratch copy and caught by its test. 109's plants are in
`results/builder109/plants/plants.txt` (14 of 14). In 109b, `results/builder109b/plants.py`
plants 109's thirteen that still apply (its renderer's flow-state plant has no code left to sit
in: the tracers choose the state, and 109b's own plant covers it), 109b's nine and the review's
three, and catches all 25 (`results/builder109b/plants.txt`):

- the speed left out of the tracers' motion; the tracers always in the first flow state; the old
  static streamlines put back; the reseeding left out; a tracer that meets a solid held there
  instead of reseeded; the generator left unseeded; a frame size other than 1280x720 accepted;
  the colour bar's ticks and the channel's label written as literals;
- review 109, suggestion 1: the configured cells read for both layouts; the source left out of
  the supply; one surface summed.

Each fails on its own assertion, not on an exception (`results/builder109b/plant_reasons.py`
for the motion plants). The tests that a picture shows the right thing read the artists the
figure holds (no arrowhead patch, no line collection but the trails) and its pixels (two flow
states at one instant give two pictures; two renders with one seed are equal to the pixel).

| Suite | Collected | Result |
|---|---|---|
| Windows | 3,573 | 3,519 passed, 67 skipped, none failed |
| WSL2 | 11,536 | 11,519 passed, 17 skipped, none failed |

109 collected 3,550 on Windows and 11,513 under WSL2; 109b adds 23 tests to
`tests/test_visualize.py` (47 to 70). On Windows the passed and skipped add to 13 more than the
collected because thirteen modules (`test_core_backend.py` and the twelve other
`test_core_*.py`) skip whole at import where `_cfdcore` is not built, and pytest counts each as
one skip without collecting a test from it (review 109, suggestion 3, which was not an error).
The WSL2 run sets `NPY_DISABLE_CPU_FEATURES=X86_V4`, as CI's core job does. `ruff format
--check`, `ruff check` and `python scripts/gen_system_map.py --check` are clean. A first
Windows run, made while WSL2 rendered the clean-out, failed one test on an allocation of
1.22 MiB, the host out of memory; run alone it passed whole.

## The videos

H.264 in yuv420p, 1280x720, 60 frames per second, crf 28, `+faststart`, encoded by the ffmpeg of
the pinned `imageio-ffmpeg` 0.8.2 (WSL2 has no ffmpeg of its own), into
`results/builder109/videos/`, replacing 109's. Each was read back with the same ffmpeg, which
reported the codec, the pixel format, the size, the rate and the frame count.

| Scenario | Simulated span (s) | Speed | Tracers | Trail (s) | Frames | Length (s) | Size (bytes) |
|---|---|---|---|---|---|---|---|
| door | 8 to 60 | 3x | 390 | 0.45 | 1,041 | 17.4 | 1,923,591 |
| dust | 8 to 120 | 6x | 390 | 0.6 | 1,121 | 18.7 | 2,738,725 |
| breach | 8 to 120 | 6x | 390 | 0.6 | 1,121 | 18.7 | 2,832,713 |
| seal | 8 to 120 | 6x | 390 | 0.6 | 1,121 | 18.7 | 2,685,326 |
| clean | 0 to 240 | 12x | 340 | 0.9 | 1,201 | 20.0 | 3,204,382 |

All are under the 5 MB aim. At crf 28 the encoder leaves faint blocks in the strip's flat,
near-white areas (the breach's last frame, drawn beside decoded:
`results/builder109b/frames/breach_strip_drawn_vs_decoded.png`); nothing is drawn there.

## The frames looked at

Frames decoded from each video (`results/builder109b/frames/`, `results/builder109b/frames.py`),
with the door's and the seal's on both sides of each edge of their flow state and a crop of the
door's wall at twice the size. The time named is the playback instant; the frame prints its
stored frame's time. No plume lies upstream of its source or crosses a solid, no trail crosses
the equipment, and the trails turn white inside the plume.

| Scenario | Frames | What they show |
|---|---|---|
| door | 9.9 and 10.1 s (both print 9.78 s) | The door shut and just opened. No stored frame lies between 9.78 and 10.14 s, so the field, the event mark and the clock stay at 9.78 s while the tracers already move in the open door's state; a 0.45 s trail carries 0.1 s of it, too little to see in one still |
| door | 12.5 s (12.26 s) | The plume enters through the door's lower half and hugs the floor to the first return, trails white inside it; both searched sensors by the door on |
| door | 14.9 and 15.1 s (14.72 and 15.08 s) | Either side of the door's closing: at 14.72 s the door's mark shown and both searched sensors on; at 15.08 s the mark gone and the plume still there |
| door | 58 s (57.83 s) | A trace below the limit in the door's corner; all off; the two searched spans on the strip |
| seal | 9.8 and 10.2 s (9.78 and 10.14 s) | Either side of the leak's opening: clean air and "no alarm yet", then the leak's mark and the first contamination at the door's foot, no sensor on yet |
| seal | 39.8 and 40.2 s (crops) | Either side of the leak's closing: the jet along the floor from the door's foot with the lower searched sensor on, the mark gone at 40.2 s |
| seal | 25 s (24.74 s) | A thin jet along the floor to the first return; the lower searched sensor on |
| seal | 118 s (117.94 s) | Clean; one span on the strip, about 11 to 64 s |
| dust | 25 s and 118 s | The plume runs west over the tool's top and down its west face to the second return, the two tool-top sensors on; at the end clean, both spans ended near 42 s |
| breach | 40 s and 118 s | The plume falls from the breached panel, splits over the tool and leaves by the second and third returns, 16.1% of the air above the limit; at the end a remnant below the limit west of the tool |
| clean | 0, 60 and 238 s | At 0 s the whole room at 100 times the limit, every trail white, all eight sensors on; at 59.79 s the configured four all off from 31 s, two searched on, pockets above the limit in the top corners, behind the hood bench and beside the server rack; at 237.69 s both layouts all off from 116 s, 2.1% of the air still above the limit. The pockets' trails are short: the air there is slow, and is shown at its speed |

The change of state at an edge is read from the tracers' motion rather than from a still
(`results/builder109b/probe_edges.py`, 20,000 tracers on the data side alone, the mean u of
those in the opening over 0.5 s of simulated time either side):

| Edge | Region (m) | Mean u before (m/s) | Mean u after (m/s) |
|---|---|---|---|
| door opens, 10 s | x < 0.25, y < 1.0 | +0.067 | +0.278 |
| door shuts, 15 s | x < 0.25, y < 1.0 | +0.253 | +0.057 |
| seal leaks, 10 s | x < 0.3, y < 0.1 | +0.036 | +0.175 |
| seal shuts, 40 s | x < 0.3, y < 0.1 | +0.109 | +0.054 |

Tracers neither cross the equipment nor pile up at a face (the same script and
`results/builder109b/probe_faces2.py`, over each video's whole clock). Of the tracers lost
before their life ends (5,426 in the door's video, 11,214 in the seal's, 11,089 in the dust's,
15,714 in the clean-out's), none enters a solid; 99% or more leave through an outlet's or an
inlet's span of the boundary, and the rest cross the boundary line within 12 mm of an outlet's
end, under half a cell and under a third of the step that took them: a straight step from an
outlet's end cell cutting its corner, not air through a wall. The tracers' density over the
room's mean falls smoothly from the faces inward, 1.11, 1.09, 1.15 cells 1 to 3 from a face in
the door's video and 1.71, 1.62, 1.53 in the clean-out's, to 0.95 and 0.78 more than six cells
from any face: no layer next to a face, the first row barely above the second. The excess away
from the supply's core is the seeding's: the supply brings in air with no tracers, so the
fresh air thins until reseeding fills it, and the effect grows with the playback speed (a life
of 1.2 s of video is 3.6 s of simulated time at 3 times and 14.4 s at 12).

## Size, shown by deposition

`docs/reports/phase7_deposition.png`: the share of the supplied particles deposited by each
run's end, 0.1 um beside 5 um, on a logarithmic axis, from the last frame's budgets (deposited
on every surface over initial plus inflow plus source). The table above carries the values;
the 5 um share is 158 to 461 times the 0.1 um share. REQ-V02 as reworded rests on it.

## Review 109's suggestions

Taken in 109b: suggestion 1 whole (a value per sensor's cell in each layout, a budget with a
source and two surfaces, an assertion per event kind, the review's three defects planted and
caught); suggestion 2 (the colour bar's ticks and the channel's label from the settings, and a
frame size other than 1280x720 refused at load, the YAML saying why); suggestion 4's first
bullet (`docs/SYSTEM.md` section 5); suggestion 5's dead code (`_dynamic`, `n`); suggestion 6
(the crf's range, 1 to 51 as validated, and the repeated scenario key, which YAML collapses
before load, no longer listed as refused). Suggestion 3 was not an error (above). Not taken, as
the prompt directs: the rest of suggestion 4 (section 4's consumer headings, the `config.py`
row's room size) and of suggestion 5 (class attribute annotations, docstring sections on the
renderer's methods and the test markers' tiers).

## Records

`docs/SYSTEM.md` 2.5 (REQ-V02 and REQ-V03 reworded, Alex, 2026-12-10), its section 3.2 rows for
the modules the data side reads, section 5's scope line (109b) and two history rows;
`docs/PROJECT_PLAN.md` (Phase 7 in progress, the two deliverables, change log rows);
`docs/STATUS.md`; the README's status paragraph.
