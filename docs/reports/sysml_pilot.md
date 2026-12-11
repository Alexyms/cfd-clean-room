# The system model's pilot: the transport march in SysML v2

**Date:** 2026-12-11 (prompt 111, branch `feature/sysml-pilot`)
**Design:** `docs/ADR/ADR-019-sysml-model.md`, sections B to G
**Tables:** `docs/reports/sysml111/tables111.md`, generated from the records beside it by
`tables111.py`, and the model's own generated views under `System-model/generated/`. This
report points at them and restates none of their numbers.

## What was built

The transport march is now written as a SysML v2 model, `System-model/*.sysml`, that the OMG
Pilot kernel compiles on this machine with no error and no warning. A Python tool,
`scripts/sysml_tool.py`, reads the kernel's export, generates the views and checks the model
against the code, the committed views, the test files and a test run's JUnit XML. CI runs all
of it on every pull request. No solver behaviour changed: under `src/` only docstrings did.

One example of what the model now does that `docs/SYSTEM.md` could not. Remove the interface
between the scalar scheme and the transport solver from the model, and the tool answers
"src/solver_transport.py imports src/scalar_scheme.py, and the model connects
solver_transport and scalar_scheme by no interface or dependency". Change one word of REQ-N01
in the model, and it answers "REQ-N01: the model's text differs from its row in
docs/SYSTEM.md section 2". Both are tests, run through the kernel
(`tests/test_sysml_tool.py::TestThroughTheKernel::test_three_plants_in_the_model_are_each_found`).

## Commits

| Commit | What |
|---|---|
| d5b07f3 | the charter and ADR-019, unchanged, with CLAUDE.md's line and SYSTEM.md section 6's row |
| c0cdec1 | the toolchain: the lock, the setup script, the model tool, the wrappers, the socket recorder |
| 4b9fab0 | the slice's model and its generated views and diagrams |
| 73d029e | the ledger with the docstrings it names |
| 675ca79 | the tests and the plants |
| ba3742e | the CI job and its pin |
| (this one) | the report, its records and tables, the plan and the status |

The tool's checks are in the toolchain's commit, not the tests': they are one file with the
kernel driver.

## What was modelled

The counts are the table "What the model holds" of
`System-model/generated/RECONCILIATION.md`.

- **Parts.** The seven of the slice, each tied to its module: the particle physics, the
  concentration boundary, the scalar scheme, the transport solver, the march, the alert monitor
  and the run file. Four parts outside the slice are named because the slice's items come from
  them or go to them: the configuration, the mesh, the flow solver and the scenario manager.
- **Items and ports.** Every array that crosses a boundary states its shape in terms of the
  grid, its element type, its layout and its SI unit, and an item marked `constant` where it
  flows is read-only to its consumer. `System-model/generated/ICD.md` is the view.
- **Requirements.** REQ-T01 to REQ-T14, REQ-A06 and REQ-N01, each with its statement, its
  rationale with the dated history, the register's own Verified By text and its status. The
  generated register reproduces SYSTEM.md's sixteen rows exactly, whitespace aside.
- **Obligations.** What a part takes on at a boundary, from section 3.2's "what to check" and
  section 4's contracts, each a requirement derived under its parent and each with a
  verification case.
- **Verification cases.** The VAL rows and the unit and integration tests the Verified By
  column names. A case names tests and never a result.
- **The ledger.** `docs/model_migration/ledger_transport.md` gives every paragraph and row of
  the covered SYSTEM.md text a destination. The script that wrote it refused to write unless
  every covered line was in a row, every model element named exists in the export and every
  docstring named exists in the source.

## The definition of done

| Item | Method | Where it is shown |
|---|---|---|
| 1. Charter and ADR-019 unchanged | inspection | commit "docs: add the charter and ADR-019": `git show HEAD:docs/CHARTER.md \| sha256sum` on that commit gives the prompt's hash, and the ADR's likewise. A Windows working tree holds the files with CRLF, so hash the blob, not the file |
| 2. The environment from the lock, from nothing | demonstration | `docs/reports/sysml111/setup_fresh.log` and `setup_again.log`; tables T1 and T4 |
| 3. The slice validates, no error, no warning | test | `TestThroughTheKernel::test_the_slice_validates_and_its_views_are_current` |
| 4. The register equals SYSTEM.md's rows | test, in the suite | `TestTheCommittedModel::test_the_generated_register_equals_system_mds_rows`, with its control beside it |
| 5. The reconciliation passes, each check fails on its plant | test | the classes `TestStructure`, `TestTraceability`, `TestVerification`, `TestDrawings`, `TestRegisterText` on small models; `TestThroughTheKernel` on the real one |
| 6. Every named test exists and passed locally | test | `TestTheCommittedModel::test_every_test_a_case_names_exists`; `sysml_tool.py reconcile --junit` on the Windows suite's JUnit file, table T7 |
| 7. Views and diagrams committed, `views --check` clean | test | the same kernel test as item 3; `System-model/generated/` |
| 8. The ledger | inspection | `docs/model_migration/ledger_transport.md` |
| 9. CI runs it, the workflow test pins it; counts, ruff, the system map | test | `tests/test_ci_workflow.py` (three tests, eight plants in T6); table T7 |
| 10. Under `src/`, docstrings only | inspection | the ledger's last table; the script that made the additions compared each module's syntax tree, docstrings removed, before and after |
| 11. Nothing leaves the machine | demonstration | tables T1 to T5 |

The CI job itself has not run: nothing was pushed. Its steps are the commands that ran here
under WSL, and the workflow test pins their names and arguments, but the first real run is on
the pull request.

## The checks and their plants

Each of ADR-019 D's four checks, the comparison of the register's text and the model's own
rules is a function of plain records lifted out of the kernel's export, so each is tested on
a small model with no kernel, on every platform, beside the plant that must fail it. The five
plants the prompt names are tests:

| Plant | Test |
|---|---|
| a test a case names renamed | `TestVerification::test_a_renamed_test_fails` |
| an import between two slice modules the model does not connect | `TestStructure::test_an_import_the_model_does_not_connect_fails` |
| a requirement's text changed in the model only | `TestRegisterText::test_a_requirements_text_changed_in_the_model_only_fails` |
| a JUnit file reporting a named test failed | `TestVerification::test_a_junit_file_reporting_a_named_test_failed_fails` |
| an element removed from under a drawing | `TestDrawings::test_an_element_removed_from_under_a_drawing_fails` |

The same five run through the kernel on a copy of the real model (`TestThroughTheKernel`).
The tests that read committed files cannot hold their own plants, so those were run against
planted copies by `docs/reports/sysml111/plants111.py`: table T6.

One plant found a defect in the tool before it was relied on. Run through the kernel, a field
item with a unit outside SI passed validation: the tool read item definitions from the
interfaces package alone, and the plant's item sat in another. The rule now reads every item
definition of the model, and the plant fails as it should.

## Nothing leaves the machine

Tables T1 to T5. The full pipeline (`sysml_tool.py all`) was run once with every TCP and UDP
socket of the WSL distribution listed every 50 ms. Its own processes, the tool and the
kernel's Java process, held loopback sockets only, and no socket of any process had a peer
other than 127.0.0.1 (T2, T3). A sampler cannot see a connection shorter than its interval, so
the pipeline was run a second time inside a network namespace that holds a loopback interface
and nothing else (`tools/sysml/netwatch.py --no-network`, no root, no change to WSL's own
networking). It ran to the end with exit 0, which a tool that needed any other address could
not have done; the two controls in T1 show the namespace does cut curl off.

The setup script, which is expected to use the network, reached github.com and its release
host for the micromamba binary and conda.anaconda.org for the packages, with the resolver's
lookups (T4). Run again it fetched nothing.

One thing Alex should know before using the toolchain on a sensitive model. The kernel
package installs a settings file that names a public server,
`ISYSML_API_BASE_PATH=http://sysml2.intercax.com:9000`, the address its `%publish`, `%load`
and `%projects` commands would use. Nothing contacted it in any run here. The tool does not
rely on that: it starts the kernel with the address set to this machine's discard port, reads
the running kernel's environment back and refuses to send it a file unless it shows that
address, and it refuses a model file that holds any of those commands or a URL before a
kernel is started. A model validated another way, for example from a notebook, has none of
those guards.

## Limits of the Pilot met

None stops ADR-019 B. Shapes in terms of the grid, units and read-only flows are all
expressible.

- **Constraints are stated, not evaluated.** The kernel compiles a constraint and does not
  solve it. What it does enforce, and the slice uses: a value bound in a base definition
  cannot be overridden (the array layout is bound once, and a field item that states another
  is an error), and a value of the wrong type is a warning, which the tool treats as an error
  (a mass unit given to a speed). "SI throughout" is left to the tool: every array item's unit
  must be built from the SI library. Each of the three is a kernel test.
- **`readonly` is not a keyword in this kernel** (0.64); `constant` is, and is what marks a
  read-only flow.
- **Names.** `analysis` is a keyword and `shape` is a member every item inherits, so the
  verification methods are capitalised and an array's shape is its `dims`.
- **Units with a superscript in their library name** (per cubic metre) are written as
  expressions (`m^-3`), which keeps the model ASCII.
- **The diagrams** are the Pilot's own layout: correct, and crowded where a part has many
  ports.

## Decisions made along the way

Each is a detail under the charter's section 5, listed so the level above can see where
judgment was used.

1. **Four parts outside the slice, the rest pending.** Only the modules the slice's items come
   from or go to are parts. The other fifteen are listed in the model as pending, and the
   structure check fails on a module that is neither. Imports that cross the model's edge are
   listed in `DSM.md` and not failed. An import between two external parts is not checked.
2. **What connects an import.** An interface between the two parts in either direction, or a
   dependency from the importer to the imported. Four dependencies stand where one module uses
   another and no item of the slice flows (the march builds the particle physics; the run file
   stores flow states).
3. **Obligations are requirements with their own identifiers** (`OBL-<parent>-<n>`), so each
   can have a verification case. A parent the model does not hold yet is named as pending; see
   the finding below for those with no parent requirement at all.
4. **Status.** The register has no status column. Every row in it is in force, so each of the
   sixteen is recorded as `accepted`.
5. **The Verified By text is kept verbatim beside the cases.** The check requires every test
   file that text names to be named by one of the requirement's cases, so the two cannot drift.
6. **"Architecture review" is an inspection case** that names the rule the reviewer applies
   (`docs/REVIEW_POLICY.md`, `CLAUDE.md`), settled at review, not in CI.
7. **Results are never in a committed view.** `reconcile --junit` writes the per-test
   outcomes beside the export, outside the repository's tracked files.
8. **Hand-drawn diagrams** live in `System-model/drawings/` and carry their element list as
   JSON in a `<metadata id="sysml-elements">` element. None exists yet, so check 4 reads
   nothing in the repository today; its tests plant one.
9. **The lock holds sha256, not the export's md5,** taken from the same environment's own
   package records; micromamba checks either. The environment is the mtb one whole, JupyterLab
   included, which nothing starts.
10. **The environment lives in one directory,** `~/.cfd-sysml`, with its own micromamba, and
    touches nothing of the mtb project's.
11. **CI also runs the tool's tests with the kernel required,** so the plants run through the
    kernel on every pull request. This is the larger part of the job's time; see finding 6.
12. **SYSTEM.md.** Beside section 6's row, its introductory sentence now says ADR-019 is a
    file, and the generated regions were regenerated because the docstring additions changed
    five modules' line counts and the source digest.
13. **The model's hash ignores line endings and each diagram carries the hash it was drawn
    from,** so a Windows checkout and CI agree and a stale diagram fails.
14. **A second measurement for item 11,** the run with no network, beside the sampling the
    prompt asks for.

## Findings for Alex

1. **Eleven obligations have no requirement in the register.** The march's restart, the
   checkpoint's atomic replacement, the frame cadence, the equipment vents, the hand-over at
   a switch, the sweep counts and the clean-out's recovery outputs are stated in section 4 and
   rest on ADR-014, ADR-015 and ADR-018 alone. The model records them as resting on the
   decision record. Whether the register should gain requirements for them is a change to the
   requirements, which is yours.
2. **Twelve obligations wait on requirements of later slices** (REQ-A01 to REQ-A04, REQ-S12.1,
   REQ-S15, REQ-S16, REQ-V01). The traceability check will fail on each the day its parent
   enters the model, until it is linked.
3. **REQ-T02's "Unit test" names no test.** The case names the two that pin the five sizes
   (`tests/test_particles.py::TestParticlePhysicsUnit::test_n_classes` and
   `tests/test_config.py::TestSimConfigValid::test_particle_attributes`).
4. **SYSTEM.md was stale in three places the work met.** It says the march calls
   `FieldHistory.record` once per step; nothing under `src/` calls it. Section 3.2's list of
   what consumes `particles.py` omits two importers (the march and the core's backend). And
   `src/march_records.py` has no cascade row. None is an undocumented coupling: the generated
   import matrix in section 3.1 has every edge. The model's generated cascade replaces the
   hand-kept lists.
5. **The public server address in the kernel's settings,** above.
6. **The CI job will take longer than ADR-019 H.2 estimated.** The estimate was two to four
   minutes. Here the pipeline takes about two (T1), and the tool's tests through the kernel,
   which decision 11 added to the job, took 6 min 34 s under WSL, since they validate a copy of
   the model twice more. With the environment's installation the job is near ten minutes.
   Removing that one step returns the job to the estimate and leaves the kernel plants to
   local runs; keeping it means a change to the tool cannot merge with a plant it no longer
   catches. The step is in the branch; say if you want it out.

## What the next slice should know

- The seed scripts that wrote the requirements' text from SYSTEM.md's rows are not in the
  repository; the suite's comparison is what holds the text. A next slice can carry its rows
  the same way: split the row at " | ", wrap at spaces only, three documentation bodies.
- A pending parent becomes an error when its requirement lands (finding 2), so the flow
  solver's and the alert monitor's slices each start by linking the obligations that wait on
  them.
- `views --check` depends on the source tree as well as the model: a new import between two
  parts, or a new module, makes the committed views stale until the model says what it is.
  That is the intent, and it means such a change needs the environment to regenerate them.
- The whole pipeline takes about two minutes here (T1).
