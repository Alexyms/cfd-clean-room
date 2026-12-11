# ADR-019: The System Model in SysML v2

## Status
Accepted, 2026-12-11, on Alex's answers to the three questions that closed the proposal
(section H). Proposed the same day by the strategy chat on his decisions of 2026-11-30 and
2026-12-11.

Alex's decisions this record rests on:

1. **2026-11-30.** The system's structure is written as SysML v2 text and is authoritative for
   it. Design history and intent stay in markdown and the ADRs. Behaviour is modelled only
   where it is a contract. Code is never simulated through the model. A CI check confirms the
   model against the code.
2. **2026-12-11.** The model replaces `docs/SYSTEM.md` and its markdown registers, the
   requirements included: the project moves to a functioning model, not documents describing
   one.
3. **2026-12-11.** The toolchain is the one Alex piloted in `mtb-suspension-twin` (its D-3 of
   2026-12-09): the OMG SysML v2 Pilot kernel, local and offline in WSL, driven by a Python tool.
4. **2026-12-11.** No Cameo. The repository's engineering views are the Pilot's generated
   diagrams. The website's few diagrams are drawn by hand as SVG, each checked against the model.
5. **2026-12-11.** The pilot slice is the transport march, which is built and settled. The
   decision tools of prompt 111 are not modelled until their design settles.
6. **2026-12-11 (H.1).** The interfaces are defined rigorously, but the model does not become a
   copy of the code. The model replaces SYSTEM.md, so everything that would be lost in the
   transfer has a plan: section B's table gives every part of SYSTEM.md a destination, and
   section G's ledger shows, slice by slice, that nothing was dropped.
7. **2026-12-11 (H.2).** CI runs the kernel's full validation on every pull request.
8. **2026-12-11 (H.3).** Requirements keep their status and their dated history on migration.
   The point of the model is the whole chain mapped out: behaviour to requirement to part, each
   with what verifies it.

## A. The picture

`docs/SYSTEM.md` is 2,558 lines. Section 2 is the requirements register, typed by hand and
pinned by `tests/test_system_map.py`. Section 3 is partly generated from the source by
`scripts/gen_system_map.py` (the import matrix, the components, the runtime edges, a content
fingerprint). Section 4 is about 2,000 lines of hand-written interface contracts. Sections 5 and
6 are the scope and a table of the ADRs. Every step of the project has edited it, and it is
where requirements, structure and contracts drift apart: a requirement changed in one place and
not in the test that pins it, a contract that describes last month's signature.

A model fixes this by making those things one set of elements that a tool reads, with the links
between them (this part satisfies that requirement, this test verifies it) checked by a program
instead of a reader.

## B. What the model holds, and where the rest of SYSTEM.md goes

**Interfaces, rigorously, without copying the code.** An interface in the model is a data
contract, not a signature. Each item that crosses between parts (the face velocities, a class's
field, the face conditions, a budget, a run file's dataset) is an item definition carrying what
a consumer relies on: its shape in terms of the grid ([ny, nx + 1] for the u faces), dtype,
layout, units from the SysML v2 quantity library, whether it is read-only to its consumer, and
its value constraints (non-negative, finite, a mass imbalance below its bound). Ports say which
part produces it and which consume it. The obligations a part takes on at that boundary
("non-negative and bounded", "settling only on the faces marked for it", "no advective flux
through a face beside a SOLID cell", "a run reaching the conservation limit is refused") become
constraints or derived requirements under their parent requirement, each with the verification
case that tests it. What a function is called, its arguments, and how it does its work stay in
the code. So the model says what must hold at each boundary, the code says how it is done, and
the check connects the two.

Every section of SYSTEM.md has a destination:

| SYSTEM.md | Goes to |
|---|---|
| 1. The system description and the product's purpose | the model's top-level documentation, and `docs/CHARTER.md` section 1 |
| 2. The requirements register | the model, verbatim, each with its status, rationale and dated amendment history |
| 3.1, 3.4 to 3.6, the generated matrix, components, runtime edges and fingerprint | generated views: the model's structure beside the source-derived graph `gen_system_map.py` keeps producing as evidence |
| 3.2 The cascade rules ("if you change X, check Y") | generated from the model's connections: the consumers of each part's items. Each row's "what to check" text becomes the item's constraints |
| 3.3 The cross-cutting concerns (array layout, SI units, the coordinate system) | constraints on the base item definitions every field item specializes, so a field item that breaks them fails validation |
| 4. The interface contracts | split four ways: the data contract to item and port definitions; the obligations to constraints and derived requirements with their verification; the description of how a module works to its docstring and its ADR; the note of where and when it was built to the ADRs' planned-against-built tables and the archive |
| 4. Retired modules | the archive, and a short note in the model's documentation naming the tag |
| 5. Scope boundaries | the model |
| 6. The ADR table | a generated index of `docs/ADR/` and `docs/ECR/` |
| The Document History | the archive. From the migration on, git and the ADRs carry the history, and each requirement carries its own |

Nothing else moves. The ADRs and ECRs (why), the reports (evidence), the charter (intent),
`CLAUDE.md` (how code is written) and STATUS and the plan (where the project stands) stay as
they are.

## C. The toolchain

- **The kernel:** the OMG SysML v2 Pilot's `jupyter-sysml-kernel`, in a micromamba environment in
  WSL `Ubuntu-24.04` that installs its own Java runtime in user space. No sudo. The environment's
  versions are pinned with their checksums, and a setup script makes it.
- **Local and offline:** the model never uses `%publish` and holds no URL; the tool refuses both,
  as the mtb tool does.
- **The tool:** `scripts/sysml_tool.py`, ported from `mtb-suspension-twin/tools/sysml_tool.py` at a
  named commit, with a provenance header like `gen_system_map.py`'s. Its MATLAB reconciler is
  replaced by a Python one. Commands: `validate` (compile every file, export the model as JSON),
  `viz` (render the diagrams), `views` (generate the documents), `query`, `all`, and `views
  --check` (read-only: fails on a stale export, a stale view, a missing diagram or a failed
  reconciliation). A thin PowerShell wrapper calls it in WSL.
- **Editing:** Syside Editor in VS Code, for highlighting while writing. The kernel is the
  judge.

## D. The checks

The reconciliation compares the model with the code and the test records. It fails on:

1. **Structure:** a part with no module, a module with no part, or an import between two modules
   that the model does not connect (the source-derived import graph of `gen_system_map.py` is
   kept as the evidence the model is checked against).
2. **Traceability:** a requirement with no satisfying part or no verification case, or an
   identifier cited and not defined.
3. **Verification:** a test a verification case names that does not exist. A case names its
   tests and nothing else. Whether they passed is read from the test run's own output (pytest's
   JUnit XML), never typed into the model: a typed "pass" is a self-report that goes stale the
   day a test changes. A test that does not run in CI (the `cuda` tests and the long validation
   rows) is marked in the model as run on the machine of record, and its case names the report
   that holds its result; the check then confirms only that the test exists and is collected.
4. **The website's diagrams:** each hand-drawn SVG carries a list of the model elements it shows.
   A listed element that no longer exists, or a connection the drawing shows that the model no
   longer has, fails the check, so a stale drawing fails rather than being published.

Each check is shown failing on a planted defect before it is relied on: a renamed test, an
import the model does not declare, a requirement edited in the model only, an element removed
from under a drawing.

## E. The views

Generated, never edited by hand, and checked by `views --check`:

- the requirements register with its rationale and status;
- the traceability matrix: behaviour, requirement, satisfying part, verification case, tests, result;
- the interface view: the parts, their ports and the items that flow;
- the dependency matrix, the model's beside the source's;
- the reconciliation report;
- the Pilot's diagrams (structure, interconnection, and the state and action views of the
  contract behaviours).

## F. The pilot: the transport march

The slice: the transport solver, the scalar scheme, the concentration boundary, the particle
physics, the march in `time_integration`, the monitor and the run file's writer, with the items
between them, the requirements REQ-T01 to REQ-T14, REQ-A06 and REQ-N01, and their verification
cases. No behaviour in the pilot.

It is accepted when:

1. the slice validates with no error or warning;
2. its requirements' text, generated from the model, equals SYSTEM.md section 2's rows for them
   exactly, ignoring whitespace;
3. the reconciliation passes on the slice, and each of its four checks fails on its plant;
4. every test the slice's cases name exists, and the CI run reports each one that runs there as
   passed;
5. CI runs the validation and the check on every pull request.

The model is built by a thread on Fable, the work having a fixed reference, the code. A reviewer
thread checks the model against the code without the builder's notes.

## G. The migration after the pilot

Slice by slice: the flow solver, the boundaries, the scenarios, the alert monitor and placement,
the compiled core and its device, configuration.

**The ledger.** Each slice's builder writes a migration ledger,
`docs/model_migration/ledger_<slice>.md`: every paragraph and table row of the SYSTEM.md text
the slice covers, each with its destination (a model element, a docstring, an ADR, or the
archive) and, for a model element, its qualified name. "Archive only" is allowed for the history
of where and when something was built, and for nothing else. The reviewer reads the ledger
against SYSTEM.md's text and the destinations, and a sentence with no destination, or a
destination that does not say it, is a blocking finding: the second kind in the review policy,
a basis for decisions lost. Where SYSTEM.md states a contract the module's docstring does not,
the docstring gains it in the same slice.

As a slice lands, its text leaves SYSTEM.md and the generated view takes its place.
`tests/test_system_map.py`'s pin of the register moves to the model. When the last slice lands,
SYSTEM.md is archived as `docs/archive/SYSTEM_legacy.md`, as the mtb project did, and
`CLAUDE.md`, the charter's table and the review commands point at the model.

## H. The questions that closed the proposal

1. **How fine the interfaces are.** Alex, 2026-12-11: rigorous, but not a literal copy of the
   code, and with a plan for anything the transfer would lose. Answered by section B (data
   contracts and obligations in the model, signatures and implementation in the code, a
   destination for every part of SYSTEM.md) and section G's ledger.
2. **Whether CI runs the kernel.** Alex, 2026-12-11: yes. CI installs the pinned environment and
   runs the full validation on every pull request, about two to four minutes a run.
3. **The requirements' status on migration.** Alex, 2026-12-11: each requirement keeps its status
   and its dated history.

## History

| Date | Change |
|---|---|
| 2026-12-11 | Proposed by the strategy chat; accepted by Alex the same day on his answers to section H. |
