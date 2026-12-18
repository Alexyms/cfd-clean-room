# Migration ledger: operating the room

ADR-019 G asks each slice of the system model for a ledger: every paragraph and table row of the
`docs/SYSTEM.md` text the slice covers, each with where it went. This is migration slice 3's,
operating the room (prompt 118, design `docs/model_migration/slice_operate.md`). It covers the rows
of REQ-A01 to REQ-A05 and REQ-A07 in section 2.4, section 3.2's rows for `scenarios.py`,
`device_lock.py` and `placement.py`, section 3.3's concerns, section 3.4's generated rows for the
four modules, and section 4's blocks for `placement.py` and `scenarios.py`. `march_records.py` has no
row in section 3.2 and no block in section 4: its part's documentation is taken from its module
docstring. The last section gives the rows of the earlier slices' ledgers that named this slice,
each with its destination now.

**How to read it.** Line numbers are those of `docs/SYSTEM.md` at commit 50dedcd, the base of this
branch. The branch regenerates section 3's generated regions (a docstring added moves a line count
and the digest) and changes no other line. A row is one unit of that text: a register row, a clause
of a cascade row, a prose paragraph or part of one, or one or more entries of a contract's code
block. "Opens" quotes the words the unit starts with, so a reader can find it; a long row appears
several times, once per clause, with the same line.

**Destinations**, as in the earlier slices' ledgers (`docs/model_migration/ledger_transport.md`,
`docs/model_migration/ledger_foundation.md`, `docs/model_migration/ledger_flow.md`):

- A model element is named by its qualified name. An obligation is named with its identifier and
  the verification case that pins it.
- `docstring:` names the module and the docstrings that say it. One docstring gained a contract in
  this slice: `src/scenarios.py`, `flow_fingerprint` (its Notes: the key classification and the
  joined state's rounding). Every other statement below that points to a docstring is one the
  docstring already makes.
- `the code:` names a definition (a name, a constant, a signature) or a committed file.
- `generated view:` is text the tool now derives from the model and the source.
- `archive only` is used for the history of where and when a thing was built, and for nothing
  else.
- The scripts that read this slice's parts (the scenario runner, the validation harness, the run
  comparison, the visualisation) are not parts of the model; they are slice 4's, and where a unit
  of text is about them it says so.

The text does not leave `docs/SYSTEM.md` in this branch: it leaves when the last slice lands.


## 2.4 Requirements

| Lines | Opens | Destination |
|---|---|---|
| 85 | \| REQ-A01 \| | REQ-A01 `CFD_Requirements::REQ_A01`: the statement is its documentation, the rationale with its dated history the documentation named `rationale`, the Verified By cell the documentation named `verifiedBy`, the status and the kind `ReqMeta`; satisfied by watchTheSensors; verified by VAL-009 `CFD_Verification::VAL009_AlertAtTheCrossingStep`; the pilot's waiting obligations OBL-A01-1 `CFD_Requirements::OBL_A01_1` (case VC-A01-1) and OBL-A01-2 `CFD_Requirements::OBL_A01_2` (case VC-A01-2) now derived from it<br>`CFD_Architecture::AlertMonitor` (its documentation: its alert and latency rules are REQ-A01 to REQ-A04's) |
| 86 | \| REQ-A02 \| | REQ-A02 `CFD_Requirements::REQ_A02`: as REQ-A01's row; satisfied by watchTheSensors; verified by VC-A02 `CFD_Verification::VC_A02_SensorsConfigured` (the Verified By cell says "Unit test": the case names the loader's tests of the sensors section and the monitor's reading of each sensor's cell); the pilot's waiting obligation OBL-A02-1 `CFD_Requirements::OBL_A02_1` (case VC-A02-1) now derived from it<br>`CFD_Interfaces::MonitoringSettings` |
| 87 | \| REQ-A03 \| | REQ-A03 `CFD_Requirements::REQ_A03`: as REQ-A01's row; satisfied by watchTheSensors; verified by VC-A03 `CFD_Verification::VC_A03_CumulativeThresholds`; the pilot's waiting obligations OBL-A03-1 `CFD_Requirements::OBL_A03_1` (case VC-A03-1) and OBL-A03-2 `CFD_Requirements::OBL_A03_2` (case VC-A03-2) now derived from it, and placement's OBL-A03-3 `CFD_Requirements::OBL_A03_3` (case VC-A03-3)<br>`CFD_Interfaces::MonitoringSettings`, `CFD_Interfaces::LayoutScore::oneUnitSetOneCounting` |
| 88 | \| REQ-A04 \| | REQ-A04 `CFD_Requirements::REQ_A04`: as REQ-A01's row; satisfied by watchTheSensors; verified by VC-A04 `CFD_Verification::VC_A04_LatencyPerSensor`; the pilot's waiting obligations OBL-A04-1 `CFD_Requirements::OBL_A04_1` (case VC-A04-1), OBL-A04-2 `CFD_Requirements::OBL_A04_2` (case VC-A04-2) and OBL-A04-3 `CFD_Requirements::OBL_A04_3` (case VC-A04-3) now derived from it<br>`CFD_Interfaces::ArrivalRecord` |
| 89 | \| REQ-A05 \| | REQ-A05 `CFD_Requirements::REQ_A05`: as REQ-A01's row; satisfied by supportDecisions; verified by VC-A05 `CFD_Verification::VC_A05_LayoutsScoredAndSearched`; its obligations OBL-A05-1 to OBL-A05-6, each in the rows of section 4 below<br>`CFD_Interfaces::SensorLayout`, `CFD_Interfaces::LayoutScore`, `CFD_Architecture::SensorPlacement` |
| 91 | \| REQ-A07 \| | REQ-A07 `CFD_Requirements::REQ_A07`: as REQ-A01's row; satisfied by supportDecisions; verified by VC-A07 `CFD_Verification::VC_A07_ClearTimes`; its obligations OBL-A07-1 to OBL-A07-3, each in the rows of section 4 below<br>`CFD_Interfaces::ClearScore` |

The rows of REQ-A06 (line 90) are the pilot's ledger's, and REQ-A08 has no row in SYSTEM.md (the
model is its only copy).

## 3.2 Cascade rules

| Lines | Opens | Destination |
|---|---|---|
| 208 | \| scenarios.py \| time_integration (built at ADR-014 step 4); scripts/visual_frames.py | generated view: `System-model/generated/DSM.md` (the connections, the cascade and the import tables), from `CFD_Architecture::CleanRoomSimulation::planToMarch` and `CFD_Architecture::CleanRoomSimulation::placementReadsFlowFingerprint`; the release batch's `CFD_Architecture::CleanRoomSimulation::batchReadsFlowFingerprint`, which the hand-kept list omits<br>scripts/visual_frames.py and the tests named are not parts: the visualisation is slice 4's |
| 208 | Built at ADR-014 step 2. intervals(), flow_states(), sources_at(t), conditions_for(interval), initial_fields() and n_flow_states unchanged | `CFD_Interfaces::IntervalPlanPort` (the timeline and the intervals), `CFD_Interfaces::ScenarioTimeline`, `CFD_Interfaces::IntervalPlan`<br>docstring: `src/scenarios.py`, `ScenarioManager.intervals`, `ScenarioManager.flow_states`, `ScenarioManager.sources_at`, `ScenarioManager.conditions_for`, `ScenarioManager.initial_fields`, `ScenarioManager.n_flow_states`<br>archive only (when it was built): ADR-014 step 2 |
| 208 | an event's start and end are interval boundaries, active from its start and expired at its end | OBL-T16-1 `CFD_Requirements::OBL_T16_1` (case VC-T16-1)<br>`CFD_Interfaces::ScenarioTimeline::intervalsAtEventBoundaries` |
| 208 | The fingerprint reads FLOW_KEYS only, over the segments in configuration order | OBL-T16-2 `CFD_Requirements::OBL_T16_2` (case VC-T16-2)<br>`CFD_Interfaces::ScenarioTimeline::flowStatesByTheVelocityKeys`<br>docstring: `src/scenarios.py`, `flow_segments`, `flow_fingerprint` (Notes, added in this slice)<br>the code: `src/scenarios.py`, `FLOW_KEYS`, `TRANSPORT_KEYS` with the comments above them |
| 208 | A state joined from pieces is the split state to the rounding of the inflow sums | OBL-T16-2 `CFD_Requirements::OBL_T16_2` (case VC-T16-2)<br>docstring: `src/scenarios.py`, the module's, `flow_fingerprint` (Notes, added in this slice) |
| 208 | sources_at returns solve_timestep's sources, one [ny, nx] rate per class | OBL-T17-1 `CFD_Requirements::OBL_T17_1` (case VC-T17-1)<br>`CFD_Interfaces::IntervalPlan` (sources: `CFD_Interfaces::SourceRate`)<br>docstring: `src/scenarios.py`, `ScenarioManager.sources_at` |
| 213 | \| device_lock.py (prompt 107; `inherited_fd` since prompt 107b) \| scripts/run_scenario.py | generated view: `System-model/generated/DSM.md` (no module under src/ imports it: its importers are the scenario runner and the validation harness, scripts and so not parts, slice 4's)<br>`CFD_Architecture::DeviceLock`, `CFD_Interfaces::DeviceClaimPort`<br>archive only (when it was built): prompts 107 and 107b |
| 213 | `DeviceLock(path=None, say=None)` takes an exclusive lock on the file `lock_path()` names | OBL-S06-1 `CFD_Requirements::OBL_S06_1` (case VC-S06-1)<br>`CFD_Interfaces::DeviceClaim` (holder, since, waited), `CFD_Interfaces::DeviceClaim::oneRunAtATime`<br>docstring: `src/device_lock.py`, `DeviceLock`, `DeviceLock.acquire`, `DeviceLock.release`, `DeviceLock.held`, `DeviceLock.fileno`, `lock_path`<br>the code: `src/device_lock.py`, `LOCK_PATH`, `LOCK_PATH_ENV`, `POLL_SECONDS` with the comments above them |
| 213 | the lock is the operating system's lock on the open file | OBL-S06-1 `CFD_Requirements::OBL_S06_1` (case VC-S06-1)<br>`CFD_Interfaces::DeviceClaim::releasedWithItsProcess`<br>docstring: `src/device_lock.py`, the module's |
| 213 | `hold_for_device(say=None) -> DeviceLock \| None` is what a run calls before it opens the device | OBL-S06-1 `CFD_Requirements::OBL_S06_1` (case VC-S06-1)<br>`CFD_Interfaces::DeviceClaim::handedToTheChild`<br>docstring: `src/device_lock.py`, `hold_for_device` |
| 213 | `inherited_fd() -> int \| None` reads `CFD_DEVICE_LOCK_FD` and refuses (ValueError) | OBL-S06-1 `CFD_Requirements::OBL_S06_1` (case VC-S06-1)<br>`CFD_Interfaces::DeviceClaim::handedToTheChild`<br>docstring: `src/device_lock.py`, `inherited_fd`, `held_here`<br>the code: `src/device_lock.py`, `INHERITED_FD_ENV` with the comment above it |
| 213 | The suites take no lock (CLAUDE.md's rule covers them). | docstring: `src/device_lock.py`, the module's<br>the code: `CLAUDE.md` (Testing: a cuda run whose record matters runs alone on the device) |
| 213 | A change to the lock's file, its variables or `inherited_fd`'s rules is one scripts/run_scenario.py's child and the harness follow. | `CFD_Architecture::DeviceLock` (its documentation)<br>docstring: `src/device_lock.py`, the module's (the runner, its child and the harness)<br>the scenario runner and the harness are scripts, not parts: slice 4's |
| 214 | \| placement.py \| docs/reports/probe76/tables76.py (ADR-015 step 5); scripts/visual_frames.py | generated view: `System-model/generated/DSM.md`, from `CFD_Architecture::CleanRoomSimulation::batchReadsTheCandidates` (the release batch, which the hand-kept list omits)<br>`CFD_Interfaces::SensorPlacementPort` (what placement gives a reader of the run files: its readers are the reports' scripts, the run comparison and the visualisation, not parts)<br>the tests named are the cases of OBL-A05-1 to OBL-A07-3 |
| 214 | The unit is (scenario, event, channel), channel k the sum of class k and every larger class | OBL-A05-2 `CFD_Requirements::OBL_A05_2` (case VC-A05-2)<br>`CFD_Architecture::CleanRoomSimulation::placementReadsTheChannels` |
| 214 | a Score's mean caps an undetected unit at its own run's t_final minus its onset | OBL-A05-2 `CFD_Requirements::OBL_A05_2` (case VC-A05-2) (the cap)<br>OBL-A05-3 `CFD_Requirements::OBL_A05_3` (case VC-A05-3) (the mean)<br>`CFD_Interfaces::LayoutScore` (mean) |
| 214 | `search` reports the units no candidate reaches and scores over the rest | OBL-A05-4 `CFD_Requirements::OBL_A05_4` (case VC-A05-4)<br>OBL-A03-3 `CFD_Requirements::OBL_A03_3` (case VC-A03-3) (two countings)<br>`CFD_Interfaces::LayoutScore::oneUnitSetOneCounting` |
| 214 | no score or search compares the two countings | OBL-A03-3 `CFD_Requirements::OBL_A03_3` (case VC-A03-3) |
| 214 | the candidates read every configuration's segments and each scenario interval's through boundary_registry | OBL-A05-5 `CFD_Requirements::OBL_A05_5` (case VC-A05-5)<br>`CFD_Architecture::CleanRoomSimulation::coverageToPlacement`, `CFD_Architecture::CleanRoomSimulation::layoutToPlacement`, `CFD_Architecture::CleanRoomSimulation::configToPlacement`<br>`CFD_Interfaces::SensorLayout::onTheCandidates` |
| 214 | Since prompt 76b the caller passes every scored scenario's configuration | OBL-A05-5 `CFD_Requirements::OBL_A05_5` (case VC-A05-5)<br>docstring: `src/placement.py`, `candidates` |
| 214 | the all-clear units read the stored frames and EventSpec.end | OBL-A07-1 `CFD_Requirements::OBL_A07_1` (case VC-A07-1)<br>`CFD_Interfaces::ClearScore::frameResolved` |

## 3.3 Cross-cutting concerns

| Lines | Opens | Destination |
|---|---|---|
| 220 | These concerns span multiple modules. | `CFD_Interfaces::FieldArray` (its documentation), as in the earlier ledgers; this slice's new items hold no array item: their arrays are attributes per unit or per event |
| 222 | **Array conventions:** | `CFD_Interfaces::SensorLayout` and `CFD_Interfaces::ClearScore` (a cell as (j, i) on the [ny, nx] grid); the scenario manager's arrays are the pilot's `CFD_Interfaces::SourceRate` and `CFD_Interfaces::ClassField`, carried by `CFD_Interfaces::IntervalPlan` |
| 224 | **Unit system:** | `CFD_Interfaces::FieldArray::siUnits`; this slice's times in seconds as SI durations: `CFD_Interfaces::TimelineEvent`, `CFD_Interfaces::ScenarioTimeline`, `CFD_Interfaces::LayoutScore`, `CFD_Interfaces::ClearScore`, `CFD_Interfaces::DeviceClaim` |
| 226 | **Coordinate system:** | `CFD_Interfaces::FieldArray::coordinateSystem`<br>`CFD_Interfaces::SensorLayout::onTheCandidates` (a stand's height above the floor) |

## 3.4 Components (generated)

| Lines | Opens | Destination |
|---|---|---|
| 243 | \| `src/device_lock.py` \| | generated view: section 3.4 of docs/SYSTEM.md, from the module's docstring by `scripts/gen_system_map.py`; `CFD_Architecture::DeviceLock` (its documentation) |
| 246 | \| `src/march_records.py` \| | generated view, as above; `CFD_Architecture::MarchRecords` (its documentation, from the module's docstring, as the module has no row in section 3.2) |
| 252 | \| `src/placement.py` \| | generated view, as above; `CFD_Architecture::SensorPlacement` (its documentation) |
| 256 | \| `src/scenarios.py` \| | generated view, as above; `CFD_Architecture::ScenarioManager` (its documentation) |

## 4 placement.py

| Lines | Opens | Destination |
|---|---|---|
| 1775 | ### placement.py --> tests/test_placement.py, tests/test_time_integration.py, tests/test_sensor_evaluation.py | generated view: `System-model/generated/DSM.md`, from `CFD_Architecture::CleanRoomSimulation::batchReadsTheCandidates`; the tests named are the cases' of REQ-A05, REQ-A07 and their obligations<br>`CFD_Architecture::SensorPlacement`, `CFD_Interfaces::SensorPlacementPort` |
| 1777 to 1781 | Built at ADR-015 steps 3 and 4 (prompts 74 and 75) | `CFD_Architecture::SensorPlacement` (its documentation)<br>docstring: `src/placement.py`, the module's<br>archive only (when it was built): ADR-015 steps 3 and 4, prompts 74, 75 and 76b |
| 1781 to 1782 | Imports boundary_registry, config, io_manager, mesh, monitor and staggered | `CFD_Architecture::CleanRoomSimulation::coverageToPlacement`, `CFD_Architecture::CleanRoomSimulation::configToPlacement`, `CFD_Architecture::CleanRoomSimulation::placementReadsRunFiles`, `CFD_Architecture::CleanRoomSimulation::gridToPlacement`, `CFD_Architecture::CleanRoomSimulation::placementReadsTheChannels`, `CFD_Architecture::CleanRoomSimulation::layoutToPlacement`; it imports scenarios as well since prompt 76c, `CFD_Architecture::CleanRoomSimulation::placementReadsFlowFingerprint`<br>generated view: `System-model/generated/DSM.md` (the import table) |
| 1782 to 1784 | The unit a layout is scored over is (scenario, event, class) | OBL-A05-2 `CFD_Requirements::OBL_A05_2` (case VC-A05-2) (the unit's index is the channel since prompt 81, as the 3.2 row says)<br>docstring: `src/placement.py`, `detection_units`, `Units` |
| 1784 to 1785 | Section H's planned `score(latencies, cells, rule, *, within)` is built without `rule` | OBL-A05-3 `CFD_Requirements::OBL_A05_3` (case VC-A05-3)<br>docstring: `src/placement.py`, `score`, `search`, `Score`<br>archive only (the departure from the plan): ADR-015 H |
| 1788 to 1799 | arrival_from_frames(frames: TransportFrames, thresholds, live, onsets, *, channels) | OBL-A05-1 `CFD_Requirements::OBL_A05_1` (case VC-A05-1)<br>`CFD_Architecture::CleanRoomSimulation::placementReadsRunFiles` (io_manager's checks), `CFD_Architecture::CleanRoomSimulation::placementReadsTheChannels`<br>docstring: `src/placement.py`, `arrival_from_frames` |
| 1800 to 1809 | arrival_from_run(run_file: RunFile \| path) -> RunArrival | OBL-A05-1 `CFD_Requirements::OBL_A05_1` (case VC-A05-1)<br>docstring: `src/placement.py`, `arrival_from_run` |
| 1810 to 1812 | RunArrival(maps, onsets, resolution, event_names, t_final, counting, | OBL-A05-1 `CFD_Requirements::OBL_A05_1` (case VC-A05-1)<br>OBL-A03-3 `CFD_Requirements::OBL_A03_3` (case VC-A03-3) (the counting required)<br>docstring: `src/placement.py`, `RunArrival`<br>the code: `src/placement.py`, `STEP_RESOLVED`, `FRAME_RESOLVED` |
| 1813 to 1815 | latency(maps, onsets) -> np.ndarray | OBL-A05-2 `CFD_Requirements::OBL_A05_2` (case VC-A05-2)<br>docstring: `src/placement.py`, `latency` |
| 1816 to 1823 | detection_units(arrivals: Mapping[str, RunArrival]) -> Units | OBL-A05-2 `CFD_Requirements::OBL_A05_2` (case VC-A05-2)<br>OBL-A03-3 `CFD_Requirements::OBL_A03_3` (case VC-A03-3) (runs of two countings refused)<br>docstring: `src/placement.py`, `detection_units` |
| 1824 to 1829 | Units(latencies [units, ny, nx], caps [units], labels | OBL-A05-2 `CFD_Requirements::OBL_A05_2` (case VC-A05-2)<br>OBL-A05-4 `CFD_Requirements::OBL_A05_4` (case VC-A05-4) (exclude_units)<br>docstring: `src/placement.py`, `Units`, `exclude_units` |
| 1830 to 1838 | score(units, cells, *, within=None) -> Score | OBL-A05-3 `CFD_Requirements::OBL_A05_3` (case VC-A05-3)<br>`CFD_Interfaces::LayoutScore`, `CFD_Interfaces::LayoutScore::frameResolvedFlagged`, `CFD_Interfaces::SensorLayout::distinctCells`<br>docstring: `src/placement.py`, `score`, `given_layout`, `Score` |
| 1839 to 1860 | candidates(mesh, configs, mount, standoff, *, stand_height=None) | OBL-A05-5 `CFD_Requirements::OBL_A05_5` (case VC-A05-5)<br>`CFD_Interfaces::SensorLayout::onTheCandidates`, `CFD_Interfaces::PlacementSettings`<br>docstring: `src/placement.py`, `candidates`<br>the code: `src/placement.py`, `STANDOFF_RTOL` with the comment above it |
| 1861 to 1873 | search(units, candidates, count, rule, *, within=None) -> Layout | OBL-A05-3 `CFD_Requirements::OBL_A05_3` (case VC-A05-3)<br>docstring: `src/placement.py`, `search`<br>the code: `src/placement.py`, `MAX_SET_COVER_UNITS` with the comment above it |
| 1874 to 1879 | Layout(cells, score, rule, method, exact, units, counting, uncovered, | OBL-A05-3 `CFD_Requirements::OBL_A05_3` (case VC-A05-3)<br>OBL-A03-3 `CFD_Requirements::OBL_A03_3` (case VC-A03-3) (the counting required)<br>`CFD_Interfaces::SensorLayout`<br>docstring: `src/placement.py`, `Layout`, `Layout.frame_resolved`<br>the code: `src/placement.py`, `GIVEN`, `ARGMIN`, `EXHAUSTIVE`, `SET_COVER`, `GREEDY` |
| 1880 to 1882 | rank(layouts) -> list[Layout] | OBL-A05-4 `CFD_Requirements::OBL_A05_4` (case VC-A05-4)<br>OBL-A03-3 `CFD_Requirements::OBL_A03_3` (case VC-A03-3)<br>`CFD_Interfaces::LayoutScore` (rank)<br>docstring: `src/placement.py`, `rank` |
| 1883 to 1884 | scenario_end(config) -> float \| None | OBL-A07-1 `CFD_Requirements::OBL_A07_1` (case VC-A07-1)<br>docstring: `src/placement.py`, `scenario_end` |
| 1885 to 1895 | clear_times(frames, thresholds, live, areas, end, *, channels) | OBL-A07-1 `CFD_Requirements::OBL_A07_1` (case VC-A07-1)<br>docstring: `src/placement.py`, `clear_times` |
| 1896 to 1903 | clear_units(runs: Mapping[str, RunFile \| path]) -> ClearUnits | OBL-A07-1 `CFD_Requirements::OBL_A07_1` (case VC-A07-1)<br>OBL-A03-3 `CFD_Requirements::OBL_A03_3` (case VC-A03-3) (the counting required)<br>`CFD_Interfaces::ClearScore` (spacing)<br>docstring: `src/placement.py`, `clear_units`, `ClearUnits` |
| 1904 to 1912 | clear_score(units: ClearUnits, cells) -> ClearScore | OBL-A07-2 `CFD_Requirements::OBL_A07_2` (case VC-A07-2)<br>`CFD_Interfaces::ClearScore`<br>docstring: `src/placement.py`, `clear_score`, `ClearScore` |
| 1913 to 1921 | flow_switches(config) -> tuple[float, ...] | OBL-A05-6 `CFD_Requirements::OBL_A05_6` (case VC-A05-6)<br>`CFD_Architecture::CleanRoomSimulation::placementReadsFlowFingerprint`<br>docstring: `src/placement.py`, `flow_switches`, `after_flow_switch` |
| 1922 to 1923 | room_clear(units) -> (times [units], cells) | OBL-A07-2 `CFD_Requirements::OBL_A07_2` (case VC-A07-2)<br>docstring: `src/placement.py`, `room_clear` |
| 1924 to 1928 | add_all_clear(units: ClearUnits, candidates, cells, count) | OBL-A07-3 `CFD_Requirements::OBL_A07_3` (case VC-A07-3)<br>docstring: `src/placement.py`, `add_all_clear` |
| 1929 to 1934 | search_roles(units, clear, candidates, count, all_clear, rule, *, within=None) -> Roles | OBL-A07-3 `CFD_Requirements::OBL_A07_3` (case VC-A07-3)<br>OBL-A03-3 `CFD_Requirements::OBL_A03_3` (case VC-A03-3) (two countings refused)<br>docstring: `src/placement.py`, `search_roles`, `Roles` |

## 4 scenarios.py

| Lines | Opens | Destination |
|---|---|---|
| 1937 | ### scenarios.py --> time_integration, placement; tests/test_scenarios.py | generated view: `System-model/generated/DSM.md`, from `CFD_Architecture::CleanRoomSimulation::planToMarch` and `CFD_Architecture::CleanRoomSimulation::placementReadsFlowFingerprint`; the tests named are the cases' of OBL-T16-1 to OBL-T17-1<br>`CFD_Architecture::ScenarioManager`, `CFD_Interfaces::IntervalPlanPort` |
| 1939 to 1943 | Built at ADR-014 step 2 (prompt 62), from ADR-014 A, B and G. | `CFD_Architecture::ScenarioManager` (its documentation: it solves, marches and writes nothing)<br>`CFD_Interfaces::IntervalPlan` (a boundary modification is an interval's flow state; the sources one rate per class)<br>docstring: `src/scenarios.py`, the module's<br>archive only (the earlier draft it replaced, get_active_sources and get_bc_modifications): ADR-014 |
| 1946 to 1950 | ScenarioManager(config, mesh): # ValueError without a scenario | OBL-T16-4 `CFD_Requirements::OBL_T16_4` (case VC-T16-4)<br>OBL-T17-1 `CFD_Requirements::OBL_T17_1` (case VC-T17-1) (a source box with no non-SOLID centre)<br>OBL-T16-2 `CFD_Requirements::OBL_T16_2` (case VC-T16-2) (the counts logged when it is built)<br>`CFD_Architecture::CleanRoomSimulation::scenariosCheckTheVents`<br>docstring: `src/scenarios.py`, `ScenarioManager` |
| 1951 to 1952 | intervals() -> list[Interval] # [t_start, t_end), covering [0, t_end) | OBL-T16-1 `CFD_Requirements::OBL_T16_1` (case VC-T16-1)<br>`CFD_Interfaces::IntervalPlan`, `CFD_Interfaces::ScenarioTimeline::intervalsAtEventBoundaries`<br>docstring: `src/scenarios.py`, `ScenarioManager.intervals`, `Interval` |
| 1953 to 1954 | flow_states() -> dict[str, dict] | OBL-T16-2 `CFD_Requirements::OBL_T16_2` (case VC-T16-2)<br>docstring: `src/scenarios.py`, `ScenarioManager.flow_states`, `ScenarioManager.n_flow_states` |
| 1955 to 1957 | sources_at(t) -> dict[int, ndarray] | OBL-T17-1 `CFD_Requirements::OBL_T17_1` (case VC-T17-1)<br>`CFD_Interfaces::IntervalPlan` (sources)<br>docstring: `src/scenarios.py`, `ScenarioManager.sources_at` |
| 1958 | conditions_for(interval) -> ConcentrationBoundary | OBL-T16-3 `CFD_Requirements::OBL_T16_3` (case VC-T16-3)<br>`CFD_Architecture::CleanRoomSimulation::scenariosBuildConcentrationBoundary`<br>docstring: `src/scenarios.py`, `ScenarioManager.conditions_for` |
| 1959 to 1960 | initial_fields() -> dict[int, ndarray] | OBL-T16-3 `CFD_Requirements::OBL_T16_3` (case VC-T16-3)<br>`CFD_Interfaces::IntervalPlan` (initial)<br>docstring: `src/scenarios.py`, `ScenarioManager.initial_fields` |
| 1961 to 1963 | FLOW_KEYS, TRANSPORT_KEYS # the segment keys the fingerprint reads, and not | OBL-T16-2 `CFD_Requirements::OBL_T16_2` (case VC-T16-2)<br>`CFD_Interfaces::ScenarioTimeline::flowStatesByTheVelocityKeys`<br>docstring: `src/scenarios.py`, `flow_segments`, `flow_fingerprint`<br>the code: `src/scenarios.py`, `FLOW_KEYS`, `TRANSPORT_KEYS` with the comments above them |

## The earlier ledgers' rows this slice completes

Each row of the pilot's, the foundation's and the flow solve's ledgers that named this slice ("the
scenarios slice", "the alert monitor and placement slice", or placement, march_records or
device_lock as a pending module), with its destination now. The rows keep their own ledger's line
numbers (SYSTEM.md at d5b07f3 for the pilot's, 80d225f for the foundation's and 5b0e827 for the
flow solve's); the destinations they already had stand beside these.

| Ledger, lines | Opens | Destination now |
|---|---|---|
| transport, 206 | \| monitor.py \| time_integration (the march hook | placement and march_records, pending then, are connected: `CFD_Architecture::CleanRoomSimulation::placementReadsTheChannels`, `CFD_Architecture::CleanRoomSimulation::marchRecordsHoldAlerts`; core_backend stays pending (slice 4) |
| transport, 208 | \| time_integration.py \| nothing in src/ imports it | its use of src/march_records.py: `CFD_Architecture::CleanRoomSimulation::marchKeepsItsRecords`, `CFD_Architecture::MarchRecords`; its use of src/core_backend.py stays slice 4's |
| transport, 208 | Since step 6b: run dispatches on config.transient to tier 2 | `CFD_Architecture::March` (its documentation: tier 2 runs the flow through the flow solver's time-accurate solve)<br>OBL-N04-2 `CFD_Requirements::OBL_N04_2` (case VC-N04-2) (the solve it runs)<br>`CFD_Architecture::CleanRoomSimulation::forcesToMarch` (the forces it records) |
| transport, 208 | Since ADR-015 step 4: FLOW_FREE_SECTIONS includes `placement` | `CFD_Interfaces::PlacementSettings` (read by supporting decisions alone), `CFD_Architecture::CleanRoomSimulation::configToPlacement`<br>docstring: `src/time_integration.py`, `flow_inputs` |
| transport, 212 | \| io_manager.py \| time_integration (built at ADR-014 step 4); monitor | placement, pending then, is connected: `CFD_Architecture::CleanRoomSimulation::placementReadsRunFiles` |
| transport, 212 | Since step 6b: /transient/ | `CFD_Architecture::RunFile` (its documentation: the transient group, for the march's tier 2)<br>OBL-N04-2 `CFD_Requirements::OBL_N04_2` (case VC-N04-2) |
| transport, 1619 | ### monitor.py --> | placement, pending then, is connected: `CFD_Architecture::CleanRoomSimulation::placementReadsTheChannels` |
| transport, 1969 to 1972 | run(config, run_file=None, *, restart=None | tier 2: `CFD_Architecture::March` (its documentation), OBL-N04-2 `CFD_Requirements::OBL_N04_2` (case VC-N04-2) |
| transport, 1979 to 1986 | # Flow states, in interval order, each once | `CFD_Architecture::March` (its documentation: each interval's flow state solved once, warm-started, or kept from another run file)<br>OBL-T16-2 `CFD_Requirements::OBL_T16_2` (case VC-T16-2) (which intervals share a state)<br>`CFD_Architecture::CleanRoomSimulation::planToMarch` |
| transport, 2029 to 2036 | smallest_stable_dt(solver, faces, n_classes) | IntervalPlan's module: `CFD_Architecture::MarchRecords`, `CFD_Architecture::CleanRoomSimulation::marchKeepsItsRecords`<br>docstring: `src/march_records.py`, `IntervalPlan`, `IntervalPlan.time` |
| transport, 2037 to 2038 | MarchStep: step, t, dt, interval, fields (read-only) | MarchStep's module: `CFD_Architecture::MarchRecords`, `CFD_Architecture::CleanRoomSimulation::marchRecordsHoldAlerts`, `CFD_Architecture::CleanRoomSimulation::marchRecordsCopyBudgets`<br>docstring: `src/march_records.py`, `MarchStep`, `copies_of` |
| transport, 2048 to 2050 | FlowSolve: fingerprint, origin | `CFD_Architecture::March` (its documentation: solved, warm-started or kept)<br>docstring: `src/time_integration.py`, `FlowSolve` |
| transport, 2065 to 2066 | air_change_rate(state, mesh) -> float | REQ-T23 `CFD_Requirements::REQ_T23` (the clean-out's outputs it serves)<br>docstring: `src/time_integration.py`, `air_change_rate` |
| transport, 2067 to 2086 | # Tier 2 (step 6b): solve_transient | `CFD_Architecture::March` (its documentation), `CFD_Architecture::RunFile` (its documentation)<br>OBL-N04-2 `CFD_Requirements::OBL_N04_2` (case VC-N04-2), OBL-N04-3 `CFD_Requirements::OBL_N04_3` (case VC-N04-3) (the forces and the Strouhal reading) |
| transport, 2186 to 2192 | write_transient_frame(step, t, u, v, p) -> None | `CFD_Architecture::RunFile` (its documentation: the transient group)<br>OBL-N04-2 `CFD_Requirements::OBL_N04_2` (case VC-N04-2) |
| transport, 2276 to 2283 | AlertTable(names, step_on, step_off, size_class | OBL-A01-1 `CFD_Requirements::OBL_A01_1` (case VC-A01-1) (the rule that opens and closes an alert, now derived from REQ-A01)<br>OBL-A03-2 `CFD_Requirements::OBL_A03_2` (case VC-A03-2) (its counting) |
| transport, 2284 to 2287 | StepSeries(step, outer, pressure_cap_hits | `CFD_Architecture::RunFile` (its documentation: tier 2's per-step series)<br>OBL-N04-2 `CFD_Requirements::OBL_N04_2` (case VC-N04-2) |
| foundation, 191 | The scenario section (ADR-014 B, step 1): SimConfig.scenario | its reader: `CFD_Architecture::CleanRoomSimulation::configToScenarios`, `CFD_Interfaces::ScenarioTimeline`, OBL-T16-1 `CFD_Requirements::OBL_T16_1` (case VC-T16-1) |
| foundation, 191 | The placement section (ADR-015 D, step 4): SimConfig.placement | its reader: `CFD_Architecture::CleanRoomSimulation::configToPlacement`, OBL-A05-5 `CFD_Requirements::OBL_A05_5` (case VC-A05-5) |
| foundation, 314 to 319 | transient: TransientSpec \| None | tier 2's reader: `CFD_Architecture::March` (its documentation), OBL-N04-2 `CFD_Requirements::OBL_N04_2` (case VC-N04-2) |
| foundation, 411 to 415 | EventSpec: name, start, duration (None for an initial) | the scenario manager's reading: `CFD_Interfaces::TimelineEvent`, `CFD_Interfaces::ScenarioTimeline`, OBL-T16-1 `CFD_Requirements::OBL_T16_1` (case VC-T16-1) |
| foundation, 416 to 418 | class_thresholds() -> tuple[float, ...] | the monitor's reading: OBL-A03-1 `CFD_Requirements::OBL_A03_1` (case VC-A03-1), now derived from REQ-A03 |
| foundation, 419 to 421 | channel_classes(sizes) -> tuple[tuple[int, ...], ...] | the readers that add them in this order: OBL-A03-1 `CFD_Requirements::OBL_A03_1` (case VC-A03-1) (the monitor), `CFD_Architecture::CleanRoomSimulation::placementReadsTheChannels` (placement) |
| flow, 204 | Since ADR-014 step 6a (prompt 67): solve_transient runs its own loop | time_integration's tier-2 route: `CFD_Architecture::March` (its documentation) |
| flow, 216 | ObstacleForces' signs (+x downstream, +y up) and the coefficients' 0.5 rho U^2 D | VAL-022's rows: run by the march's tier 2 (`CFD_Architecture::March`, its documentation); the harness rows are scripts/benchmark.py's, slice 4's |
