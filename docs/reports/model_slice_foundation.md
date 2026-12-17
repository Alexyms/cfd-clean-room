# Migration slice 1: the foundation (prompt 116)

**Date:** 2026-12-17
**Branch:** `model/slice-foundation`, off `origin/main` at `80d225f`
**Design:** `docs/model_migration/slice_foundation.md` (the strategy chat's, committed unchanged;
sha256 `036e7c8c...a4a36`, checked against the prompt's)
**Ledger:** `docs/model_migration/ledger_foundation.md`

## What was done

The first of four slices that move what `docs/SYSTEM.md` alone still holds into the model. The
foundation is the five modules every other part reads before any field exists: the configuration
(`src/config.py`), the physical constants (`src/constants.py`), the boundary registry
(`src/boundary_registry.py`), the mesh (`src/mesh.py`) and the staggered layout
(`src/staggered.py`). The design's elements are applied as written; what this build found wrong
or awkward in them is under "Model feedback".

1. **The parts.** `config` and `mesh` were named before as external parts; they are modelled now.
   `constants`, `boundary_registry` and `staggered` are new. Each definition's documentation says
   what the module does and what it never does. `constants` and `boundary_registry` are allocated
   to `defineTheRoom`, `staggered` to `representTheRoomOnAGrid`, and the three leave the pending
   list.
2. **The items.** `Configuration`, empty before, holds nine parameter groups, each an attribute
   definition naming its keys' meaning and the function that reads them, with the constraints of
   REQ-C01 to REQ-C03. `Grid` gains its per-axis arrays, its stretching and its cell
   classification with the obstacle rule. New: `PhysicalConstants`, `StaggeredLayout` (the 2D
   design constraint REQ-S07, which `FaceVelocities` now specialises), `EdgeCoverage`, and
   `EdgeCellInputs` with its two arrays (see feedback 2).
3. **The ports and connections.** Three new ports carry the constants, the layout with the
   edge-cell inputs, and the coverage. Every import between two parts the model holds is
   connected: fourteen new interfaces and one dependency, listed below.
4. **The requirements.** REQ-C01 to REQ-C04, REQ-S07, REQ-S11 and REQ-S12.1, each SYSTEM.md's row
   word for word with its rationale, dated history and Verified By text, accepted, with its kind
   and satisfy link as the design's table says. Their cases: three architecture reviews (REQ-C01,
   REQ-C04, REQ-S07), VAL-001 and VAL-002 for REQ-S07, and tests for REQ-C02, REQ-C03, REQ-S11 and
   REQ-S12.1.
5. **The obligations.** Thirty-one new, from section 3.2's "what to check" for the five modules
   and section 4's statements of what holds at each boundary, each with its verification case
   naming the tests SYSTEM.md names or, where it names none, the tests that pin the statement;
   three are settled at review. The pilot's waiting OBL-S12.1-1 is derived from REQ-S12.1 now.
   OBL-S13-1 (the face velocities' contract) waits on REQ-S13, the flow slice's.
6. **The logical layer.** The fourteen undirected `connect` lines of `CFD_Logical::CleanRoomTool`
   are replaced by the design's sixteen named dependencies, each from the function that receives
   to the one that provides, with the design's words for what flows. The tool reads them
   (`FunctionLinkFact`), `ALLOCATION.md` lists them and each function's providers, and the
   functions' diagram draws them.
7. **The tool.** Two rules are new, each shown failing on its plant: an interface carries an item
   (`check_interfaces_carry_items`: a connection no item flows across is a dependency), and the
   functions' links are directed and between functions of the tool (in `check_allocation`).
8. **The ledger and the docstrings.** Every non-blank line of the covered SYSTEM.md text lies in a
   row of the ledger with its destination; five docstrings gained a contract SYSTEM.md states
   (the ledger's last table).

## Counts

| | Before (`80d225f`) | After | New |
|---|---|---|---|
| Parts modelled | 10 | 15 | 3 new, 2 from external |
| Parts external | 4 | 2 | |
| Item definitions | 65 | 76 | 11 |
| Attribute definitions (the configuration's groups) | 0 | 9 | 9 |
| Port definitions | 14 | 17 | 3 |
| Ports on parts | | | 18 |
| Interface definitions | | | 3 |
| Interfaces between parts | 26 | 40 | 14 |
| Dependencies between parts | 8 | 9 | 1 |
| Links between functions | 14 undirected | 16 directed | |
| Requirements | 40 | 47 | 7 |
| Obligations | 33 | 64 | 31, and 1 derived that waited |
| Verification cases | 78 | 118 | 40 |
| Tests named | 175 | 266 | 91 |
| Modules pending migration | 15 | 12 | |
| Diagrams | 6 | 11 | FoundationView and OutsideInputsView; SchemeView, RunFileView and DecisionInputsView split off (decision 4) |

The counts are `System-model/generated/RECONCILIATION.md`'s at each commit; ports on parts and
interface definitions are counted from the diff.

## The connections

Every import between two modules whose parts the model holds, where one part is modelled, is a
connection; `DSM.md`'s import table shows each beside the source's graph.

| Connection | Kind | Provider | Consumer | Import it answers |
|---|---|---|---|---|
| `configToMesh` | interface, ConfigurationContract | config | mesh | `src/mesh.py` imports `src/config.py` |
| `configToStaggered` | interface, ConfigurationContract | config | staggered | `src/staggered.py` imports `src/config.py` (the obstacles) |
| `configToRegistry` | interface, ConfigurationContract | config | boundary_registry | `src/boundary_registry.py` imports `src/config.py` |
| `configToFlowSolver` | interface, ConfigurationContract | config | solver_staggered | `src/solver_staggered.py` imports `src/config.py` |
| `configToScenarios` | interface, ConfigurationContract | config | scenarios | `src/scenarios.py` imports `src/config.py` |
| `gridToStaggered` | interface, GridContract | mesh | staggered | `src/staggered.py` imports `src/mesh.py` |
| `gridToFlowSolver` | interface, GridContract | mesh | solver_staggered | `src/solver_staggered.py` imports `src/mesh.py` |
| `gridToScenarios` | interface, GridContract | mesh | scenarios | `src/scenarios.py` imports `src/mesh.py` |
| `constantsToParticles` | interface, ConstantsContract | constants | particles | `src/particles.py` imports `src/constants.py` |
| `layoutToBoundary` | interface, LayoutContract | staggered | boundary_concentration | `src/boundary_concentration.py` imports `src/staggered.py` (the edge-cell inputs, the face shapes) |
| `layoutToTransport` | interface, LayoutContract | staggered | solver_transport | `src/solver_transport.py` imports `src/staggered.py` |
| `layoutToMarch` | interface, LayoutContract | staggered | time_integration | `src/time_integration.py` imports `src/staggered.py` |
| `layoutToFlowSolver` | interface, LayoutContract | staggered | solver_staggered | `src/solver_staggered.py` imports `src/staggered.py` |
| `coverageToBoundary` | interface, CoverageContract | boundary_registry | boundary_concentration | `src/boundary_concentration.py` imports `src/boundary_registry.py` |
| `scenariosBuildTheRegistry` | dependency | boundary_registry | scenarios | `src/scenarios.py` imports `src/boundary_registry.py`: it builds each interval's registry and hands it on, and reads no coverage |

Twelve of the pilot's interfaces are checked now that `config` and `mesh` are modelled
(`configToParticles`, `configToBoundary`, `configToTransport`, `configToMarch`, `configToMonitor`,
`configToBatch`, `gridToBoundary`, `gridToScheme`, `gridToTransport`, `gridToMarch`,
`gridToMonitor`, `gridToBatch`); each answers an import, and none needed a change. The imports of
the pending modules (boundary_staggered, boundary_vents, core_backend, forces, momentum,
placement, pressure, turbulence) of the five are listed in `DSM.md` as crossing the model's edge.
Every import was explained by the design: none is a finding.

## The model's changes

| File | Change |
|---|---|
| `01_context.sysml` | the documentation names the foundation and the two parts outside the slices; three modules leave `PendingModules` |
| `02_interfaces.sysml` | `Grid` extended with five new array items; `Configuration` filled with nine attribute definitions and five constraints; `PhysicalConstants`, `StaggeredLayout`, `EdgeCoordinates`, `EdgeSolidMask`, `EdgeCellInputs`, `EdgeCoverage` added; `FaceVelocities` specialises `StaggeredLayout`; `ConstantsPort`, `LayoutPort`, `CoveragePort` and their three contracts added |
| `03_architecture.sysml` | `ConfigurationLoader` and `MeshBuilder` modelled; `PhysicalConstants`, `BoundaryRegistry`, `FieldLayout` added; new ports on the pilot's parts and on `FlowSolver` and `ScenarioManager`; the fifteen connections |
| `03_logical.sysml` | the three allocations; the sixteen directed links replace the fourteen connects |
| `05_requirements.sysml` | the seven requirements, the thirty-one obligations, their satisfy links and seven derivations; OBL-S12.1-1's pending parent removed |
| `06_verification.sysml` | forty cases |
| `07_views.sysml` | `FoundationView` and `OutsideInputsView` draw the new connections; `StepView`, `RecordsView` and `DecisionView` each split in two, `SchemeView`, `RunFileView` and `DecisionInputsView` taking half (decision 4) |

## Checks run

| Check | Method | Result |
|---|---|---|
| The design file's hash | inspection | equal to the prompt's; the committed copy's blob hashes the same |
| `sysml_tool.py all`, `views --check` | test | the slice validates with 0 errors and 0 warnings; eleven diagrams drawn whole; every check of the reconciliation passes with no finding; `views --check` clean |
| The seven requirements' text against SYSTEM.md's rows | test | `TestTheCommittedModel::test_the_generated_register_equals_system_mds_rows`, with its control |
| The seven's kinds and satisfiers, the parts and the links against the design's tables | test | `TestTheFoundationSlice`, each with its control; `test_the_facts_are_the_models` on the export |
| Every import of the five connected | test | `TestTheFoundationSlice::test_every_import_of_the_foundation_is_connected`, and check 1 |
| An import the model does not connect, an interface whose item is removed, an undirected link | test | `test_the_foundations_plants_are_each_found` through the kernel (the first and the last in one copy, found by the reconciliation; the second in another, refused at validation); `TestFoundationRules` on records |
| The functions' diagram drawn from the links, under the element limit | test | `TestTheFoundationSlice::test_the_functions_diagram_is_drawn_whole_from_the_links` |
| The ledger: every covered line in a row; every named model element and docstring exists | inspection and test | the coverage script below; `test_every_model_element_the_ledger_names_exists`, `test_every_docstring_the_ledger_names_exists`, `test_every_obligation_has_a_row_of_the_ledger` |
| Nothing under `src/` changed but docstrings | inspection | each changed module's syntax tree, docstrings removed, equal before and after |
| Collected counts on both platforms | test | Windows 4,003 before, 4,017 after; WSL 11,966 before (a `git archive` of `80d225f`), 11,980 after: 14 added on each, none removed |
| ruff, `gen_system_map.py --check`, `tests/test_ci_workflow.py` | test | `ruff format --check` and `ruff check` clean; the system map current; the workflow and system-map tests 58 passed |
| `tests/test_sysml_tool.py` under WSL with the kernel required (`CFD_REQUIRE_SYSML=1`) at `ffa423f` | test | 237 passed, none skipped |
| The Windows suite at `ffa423f` | test | 3,943 passed, 87 skipped, none failed (a module skipped whole counts once in the collection and per test here, as in prompt 115) |

The ledger's coverage was checked by listing every non-blank line outside code fences in the
covered ranges of SYSTEM.md at `80d225f` (lines 39, 43, 45, 76 to 79, 191 to 195, 220 to 226, 302
to 551, 553 to 578, 580 to 608, 610 to 650) that no row's line range holds: none. The docstrings
were compared with `ast.dump` of each module, every docstring statement removed, at `80d225f`
and at the branch: equal for `src/config.py`, `src/staggered.py` and `src/boundary_registry.py`.

## Decisions made here

1. **An interface carries an item, as a rule of the tool.** The design says a connection is an
   interface when an item of the design flows across it and a dependency otherwise; the tool had
   no check of it, so "an interface whose item is removed" passed. `check_interfaces_carry_items`
   fails an interface whose provider's port definition carries no item. It is one of the model's
   own rules, which run at validation, so a model breaking it does not validate; the kernel test
   plants it in a copy of its own. The small test model gained a port with one item for it.
2. **The functions' links in the tool.** A link is read as `FunctionLinkFact` (name, receiver,
   provider, what flows). An undirected `connect` left among the functions, and a link to a name
   that is no function of the tool, are structure findings.
3. **How the design's elements were written.** The configuration's nine groups are attribute
   definitions (`RoomSettings` and the like), so the interface view names them; the grid's
   per-axis arrays are five array items; the three new ports needed three interface definitions
   (`ConstantsContract`, `LayoutContract`, `CoverageContract`), which the design does not name.
4. **Three views split.** The grid's new arrays are behind every port that carries an array, and
   the renderer stopped `StepView`, `RecordsView` and `DecisionView` short of their 1,000 elements
   (a probe drew all eleven and found those three cut). Each is split in two: the scalar scheme's
   interface goes to `SchemeView`, what the run file keeps of the march to `RunFileView`, and what
   the release batch is given and reads to `DecisionInputsView`. Every connection is still drawn
   by a view, which the view rule checks, and the kernel test of an oversized view now plants it
   in `RunFileView`.
5. **The obligations' parents and satisfiers.** The obstacle rule (OBL-S12.1-6) is under REQ-S12.1,
   since it gives every layer the same vent faces; the face velocities' contract (OBL-S13-1) waits
   on REQ-S13. The configuration's refusals are fourteen obligations under REQ-C02, one per section
   or concern, whichever slice reads the section. Obligations of a capability are satisfied by
   `defineTheRoom`, or by `representTheRoomOnAGrid` where the layout or the mesh holds them
   (OBL-S12.1-4, OBL-S12.1-6); those of a design constraint by `mesh` or `staggered`.
6. **VAL-001 and VAL-002 are cases now.** REQ-S07's Verified By names them, so each is a case
   verifying REQ-S07; the flow slice adds REQ-S02 and REQ-S03 to them.
7. **REQ-S07's satisfier.** The design's table gives `staggered` alone, with `solver_staggered`
   joining with the flow slice; `logical_layer.md` gives both. The design is applied, and the
   classification test reads the deferral from the design file rather than allowing any
   difference (feedback 1).
8. **SYSTEM.md's generated region.** The docstrings move `docs/SYSTEM.md`'s generated line counts
   and digest, which CI checks; the region was regenerated and no other line of SYSTEM.md written.
9. **Commit states.** The commits follow the prompt's order; the committed-model tests that read
   the generated views fail between the model's commits and the views' commit.
10. **Three obligations corrected before the commits were final.** A re-read against the loader
    found OBL-C02-1, OBL-C02-12 and OBL-C02-13, and the configuration's `validatedAtLoad`
    constraint, stating more than the code refuses: only the blocks that list their keys refuse an
    unknown key (the domain, fluid and particle sections do not), a class with no limit of its
    diameter is refused where the limits are read and not at load, and a stand height given
    without a stand is checked too. Each now says what the loader does; the corrections are folded
    into the commits they belong to.

## Model feedback

1. **REQ-S07's satisfiers differ between the two designs.** `slice_foundation.md` has `staggered`
   (solver_staggered joins later); `logical_layer.md`'s classification has `staggered,
   solver_staggered`. One of the two needs amending when the flow slice lands.
2. **The edge-cell inputs have no item in the design.** `LayoutPort` carries "the edge-cell
   inputs", which the item list does not define. They are typed here by `EdgeCellInputs`
   (coordinates and a SOLID mask per edge, transcribed from SYSTEM.md's staggered block), whose
   documentation also covers the obstacle faces' counterpart. The strategy chat may want them a
   member of `StaggeredLayout`, or an item of its own design.
3. **The reference air properties are not constants.** `PhysicalConstants` is to hold gravity,
   the Boltzmann constant and the reference air properties; `src/constants.py` holds the first two,
   and the air's density, viscosity, temperature and mean free path are configuration keys (the
   fluid section). The item's documentation says so and carries the two the module holds. Either
   the item leaves the air out, or REQ-C04's "air properties at standard conditions" is read as
   defined once in the configuration.
4. **One name, two elements.** `PhysicalConstants` is both the item (`CFD_Interfaces`) and the
   part's definition (`CFD_Architecture`), as the design's tables say. The kernel accepts it; a
   reader of an unqualified name meets two things.
5. **EdgeCoverage's velocity.** The design says the condition holds the prescribed normal and
   tangential velocity; the registry holds the x and y components, which are the normal and the
   tangential one by the edge. The item keeps x and y and says so.
6. **Links the design does not draw.** The fourteen connects had `runAScenario` to `watchTheSensors`
   and to `recordAndPresent`; the sixteen links have neither. The march orders the monitor's
   reading and writes the frames and checkpoints (REQ-T18 to REQ-T22 sit on `runAScenario` and
   `recordAndPresent`), so the records' link from the scenario's run may be missing.
7. **The constants' definitions** in the design's coverage have no block of their own in
   SYSTEM.md section 4; the ledger covers the 3.2 row, the 3.4 row and REQ-C04.
8. **The grid's arrays weigh on every drawing.** Every array item refers to `Grid`, which now
   holds nine arrays, so every view that shows a port carrying an array grew; three views passed
   the renderer's limit (decision 4). A lighter `Grid`, or array items that do not refer to it,
   would keep the views whole as the slices add more.
9. **The configuration's contract spans other slices.** Its block in section 4 states the transient,
   turbulence, placement and backend sections, which other modules read. Their refusals at load are
   obligations here under REQ-C02; how each section is read is left to its reader's slice.
10. **SYSTEM.md is stale in one place:** "the fifteen keys above" of SOLVER_KEYS; the list holds
    sixteen since `solver.backend` (prompt 96).
11. **Three sections accept an unknown key.** The domain, fluid and particle sections do not list
    their keys, so an extra key there loads unread; every key they hold is required, so a
    misspelt one is refused as missing. REQ-C02's rationale names unknown keys only on a boundary
    segment. Whether those sections should list their keys is a requirement question.

## Round 1 fix (prompt 116b)

Test 116's F1: OBL-C02-4 states that the outflow of a closed box equals its inflow to within
1e-9 relative, and the three tests that VC-C02-4 names pass with `BALANCE_TOLERANCE` at 1.0e-2,
because every case they hold sits far from the edge. The code was not shown wrong; the number
was unpinned.

**The rule, as Step 0 read it** (`src/config.py`, `_check_fixed_flow_outlets`): a closed box (no
pressure outlet, every fixed-flow outlet states a velocity) loads when
`abs(inflow - outflow) <= 1e-9 * max(abs(inflow), outflow)`, with `inflow` the configured
inflow on the configured extents and `outflow` the sum of the stated velocities times their
extents. The constant's other site, the recirculation check, is a different rule (a fan returns
what it draws) and is out of scope.

**Step 0** reproduced the gap on an unchanged `a58fcd0` archived outside the checkout: the
three named tests and classes pass with the constant at 1.0e-2 (T2).

**The test** is `TestBalanceWithComponentInlets::test_a_closed_box_balances_to_one_part_in_a_billion`
in `tests/test_config.py`, four labelled cases at a relative mismatch of 0.9e-9 and 1.1e-9, on
both signs, around a one-metre bottom inlet of 0.5 m^2/s and a one-metre top outlet. It states
the number as a literal, computes each case's relative mismatch from the flows it built and
asserts which side of 1e-9 that is before it loads the configuration, and asserts the
`ValueError` type and message on a refusal. It does not import the constant. VC-C02-4 already
names the class whole, so the case and the model are unchanged. The kernel class of
`tests/test_sysml_tool.py` was not run, because no file of `System-model/` changed.

**The plants** are in T1 and T2 of `docs/reports/probe116/tables116.md`, generated by
`docs/reports/probe116/tables116.py` from `records/round2_plants.json` and
`records/round2_checks.json` (`plants116b.py` and `checks116b.py` make them). P1 to P6 each fail
the cases the prompt named and no others. P7, the recirculation site's tolerance moved to
1.0e-2, survives: that site's tolerance is not pinned by this test, and the finding goes to the
cycle report, as the prompt directs. Under P6 only an outflow smaller than the inflow is
still refused, so P6 also fails the existing tests that expect a refusal where the outflow is
the larger number (T1 lists them); they are recorded and left as they are. (Corrected in prompt
117: this sentence first said the opposite.)

**Decisions made here.**

1. A loading case also asserts the room's two boundary names, so that a load which dropped a
   boundary would not pass as balanced.
2. The refusal's message pattern is `the stated outflow .* differs from the inflow`, as the
   prompt gave it; the numbers in the message are not asserted, since `.6g` prints both flows
   as 0.5 at these offsets.
3. The prompt's count of the four files' tests is one below what they collect on `a58fcd0`.
   The cause of that one is not examined here. What this round adds is the four ids in T2,
   which is what the check reads.

## Stop conditions

None was met. Every sentence of the covered text has a destination; every import between the
slice's modules and the model's parts is explained by the design (the one with no item is the
scenario manager building the registry, a dependency); the seven requirements are carried word
for word; and nothing under `src/` but docstrings changed.
