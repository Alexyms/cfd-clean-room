# Phase 7 step 1: the animated visualizations

**Date:** 2026-12-10
**Prompt:** 109 (branch `phase7/visualize`)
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
- **Faint streamlines** of the flow state in force. An interval is [start, end), the scenario's
  rule, so the door's and the seal's event states show from the event's start.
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

Playback runs on a uniform clock from 2 s before the onset, at 30 frames per second, and each
video frame shows the latest stored frame at or before its instant with that frame's own time;
nothing is interpolated. Alex accepted the five stills on 2026-12-10, with the speeds and spans
below.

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
prompt names was planted in a scratch copy and caught by its test, with five settings refusals,
the renderer's flow state and three of the encoder's
(`results/builder109/plants/plants.txt`, 14 of 14). One plant tried during the build, the
nearest frame against the renderer's status test, was not caught by that test, which does not
separate the nearest frame from the latest at its instants; the clock's own tests catch it.

| Suite | Collected before | Collected after | Result |
|---|---|---|---|
| Windows | 3,503 | 3,550 | 3,496 passed, 67 skipped, none failed |
| WSL2 | 11,466 | 11,513 | 11,496 passed, 17 skipped, none failed |

Before is the tree less `tests/test_visualize.py`, which is all this branch adds to the suite (47 tests). The WSL2 run sets `NPY_DISABLE_CPU_FEATURES=X86_V4`, as CI's core job does. `ruff format --check`, `ruff check` and `python scripts/gen_system_map.py --check` are clean.

## The videos

H.264 in yuv420p, 1280x720, 30 frames per second, `+faststart`, encoded by the ffmpeg of the
pinned `imageio-ffmpeg` 0.8.2 (WSL2 has no ffmpeg of its own); each was read back with the same
ffmpeg, which reported the codec, the pixel format and the size.

| Scenario | Simulated span (s) | Speed | Frames | Length (s) | Size (bytes) |
|---|---|---|---|---|---|
| door | 8 to 60 | 4x | 391 | 13.0 | 229,384 |
| dust | 8 to 120 | 8x | 421 | 14.0 | 302,709 |
| breach | 8 to 120 | 8x | 421 | 14.0 | 332,534 |
| seal | 8 to 120 | 8x | 421 | 14.0 | 263,458 |
| clean | 0 to 240 | 16x | 451 | 15.0 | 563,517 |

## The frames looked at

Three frames of each video, decoded from the MP4 (`results/builder109/frames/`): before the
onset, during the event, near the end. No plume lies upstream of its source or crosses a solid.

| Scenario | Before the onset (9 s) | During | Near the end |
|---|---|---|---|
| door | Clean air; every sensor off, "no alarm yet" | 12.3 s: the plume enters through the door's lower half and hugs the floor to the first return; both searched sensors by the door on; configured "no alarm" | 57.8 s: a trace below the limit in the door's corner; all off; the strip shows the two searched sensors' spans |
| dust | Clean | 25 s: the plume runs west over the tool top, which is the way the flow runs there, and down the tool's west face to the second return; the two searched sensors on the tool top on | 117.8 s: clean; both spans ended near 42 s |
| breach | Clean | 39.9 s: the plume falls from the breached panel, splits over the tool and leaves by the second and third returns; 16% of the air above the limit | 117.8 s: a remnant below the limit west of the tool; nothing above the limit |
| seal | Clean | 24.7 s: a thin jet along the floor from the door's foot to the first return; the lower searched sensor on | 117.6 s: clean; one span, 11 to 64 s |
| clean | 0 s: the whole room at 100 times the limit; all eight sensors on | 59.4 s: the configured four all off since 31 s, two searched on by the door; pockets above the limit in the top corners outside the supply, behind the hood bench and beside the server rack | 237.7 s: both layouts all off, about 2% of the air still above the limit in the top corners and behind the hood bench |

At 59.4 s in the clean-out the limit's line passes under the configured `near_door` marker,
which is drawn off. Its cell reads 0.09 of the limit on that frame and at most 0.95 after 31 s;
the line runs two to three cells east of it, within the marker's width
(`results/builder109/near_door.py`).

## Size, shown by deposition

`docs/reports/phase7_deposition.png`: the share of the supplied particles deposited by each
run's end, 0.1 um beside 5 um, on a logarithmic axis, from the last frame's budgets (deposited
on every surface over initial plus inflow plus source). The table above carries the values;
the 5 um share is 158 to 461 times the 0.1 um share. REQ-V02 as reworded rests on it.

## Records

`docs/SYSTEM.md` 2.5 (REQ-V02 and REQ-V03 reworded, Alex, 2026-12-10), its section 3.2 rows for
the modules the data side reads and a history row; `docs/PROJECT_PLAN.md` (Phase 7 in progress,
the two deliverables, a change log row); `docs/STATUS.md`; the README's status paragraph.
