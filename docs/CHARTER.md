# CFD Clean Room: Charter

**Status:** Accepted by Alex, 2026-12-11. Amended only by Alex, with the date.

Every session on this project reads this first, at every level. It says what the work is for,
what good work looks like, who decides what, and when to stop. It points to where rules are
held and does not copy them: how to write code is in `CLAUDE.md`, how to grade a finding is in
`docs/REVIEW_POLICY.md`, and the decisions are in the ADRs.

## 1. What the tool is for

The tool answers questions a person designing or running a cleanroom has to decide:

- where the sensors go, judged by how much of the room's air they cover, not by a list of
  events;
- where a release came from, given which sensors alarm and which stay quiet;
- how long it is until the room is clean again after an event;
- how a change of layout (a vent, a return, the equipment's arrangement and, later, people
  and their routes) moves where contamination goes and settles.

Its claims are comparative, not absolute (Alex, 2026-10-09). It says this layout is better than
that one by this metric, robustly or as a tie. It does not defend absolute particle counts. It
is held to industrial cleanroom standards, with semiconductor-fab accuracy the ideal, and it
counts particles as ISO 14644-1 does, cumulatively.

Its public face is written for director-level readers. It is a tool that drives decisions:
the decision and its outcome come first, the technical work second, as the reason to trust it.

## 2. What good work looks like

- **Fix what is wrong, refuse what is not supported, add nothing else** (Alex, 2026-10-08).
  Requirements can be questioned, and the right time to question one is before building
  around it.
- **Size the work to the decision it feeds.** A pass whose every plausible outcome leads to
  the same next step does not run. Every few rounds, ask whether the thing being perfected is
  the right size, not just whether it is right.
- **Use a validated tool before writing new numerics.** Write code where no existing tool does
  the job.
- **State a claim per metric,** with ties and limits beside it. One combined score is fitted to
  the result it was meant to judge (the Phase 3 gate).
- **Predictions before runs,** in their own commit, each with the mechanism behind it and what
  each outcome would mean. Frozen once committed. A failed prediction is a finding, not a
  failure.
- **Every test is shown failing on a planted defect** in the path it guards. A check must not
  share its answer with what it checks: recompute from the records with independent code.
- **Check the thing itself, not a report of it.** A picture is checked by its pixels, not by a
  flag saying what should be visible (prompt 109's arrowheads passed three checks that way).
  A builder's summary is a claim until the artifacts confirm it.
- **Numbers live in tables generated from the records.** Prose points at the table.
- **The language fits the job:** C++ and CUDA for the core, Python for orchestration and the
  reference, whatever suits elsewhere, with the choice explained.

## 3. Where things are held

| What | Where |
|---|---|
| Intent, standards, decision rights | this charter |
| Structure, interfaces, requirements and their verification | the SysML v2 model (ADR-019). It is the design the code is built to. `docs/SYSTEM.md` is retired: the parts it alone described are in the model, and it is archived, unchanged, as `docs/archive/SYSTEM_2026-12-18.md` (prompt 119); nothing new is written to it |
| Decisions, with the alternatives and why | the ADRs and ECRs |
| Evidence | the reports and their generated tables, `benchmarks/results.jsonl` |
| Where the project stands | `docs/STATUS.md`, `docs/PROJECT_PLAN.md` |
| Coding, testing and machine rules | `CLAUDE.md` |
| How findings are graded | `docs/REVIEW_POLICY.md` |

## 4. Who does what

- **Alex** decides. Section 5 lists what is his alone.
- **The strategy chat** (claude.ai) holds the architecture and authors the model's design
  elements: the requirements with their status and history, the parts and how they connect,
  the interface contracts (shapes, units, constraints), which part satisfies which requirement,
  and the design of each migration slice. It writes them in its own checkout of the repository
  (`C:\Users\tomat\Projects\cfd_model`, a git worktree), never in the folder builders work
  in, and Alex validates, commits and pushes them. It also writes the design briefs and, for now,
  the prompts, takes the decisions to Alex, and audits the levels below from time to time.
- **The project orchestrator** (the Claude Code project) runs a prompt's whole cycle. It
  starts the builder, checks the builder's commits against its report, runs the reviewer and
  then the tester, triages by the review policy, and runs a fix pass only for a blocking
  finding. It never certifies work itself; it checks what can be counted.
- **Threads** build and check to the model. A builder adds to the model only what its prompt
  hands it verbatim, and keeps the model's bookkeeping current: verification cases pointed at
  real tests, the generated views, the migration ledgers. A thread that finds a design element
  wrong, missing or awkward to build to does not edit it: it reports it under "Model feedback",
  and the strategy chat decides. The orchestrator starts every thread; Alex never starts one by
  hand. The project's default thread model is Sonnet; a builder that needs Opus is started in
  Remote Control mode, where a requested model holds. Every thread states its model on its first
  line, and the orchestrator checks it before using the result. A check that cannot get a model
  different from its builder's runs anyway on a fresh context and is marked same-model in the
  report. Threads run one after another, never in parallel. A pass never reviews its own output.
  Work with a fixed reference may run largely on its own; open questions keep Alex involved.

## 5. Decisions reserved to Alex

- A change to a requirement or to the scope.
- A physics or model choice (a scheme, a closure, a boundary treatment, an assumption a result
  rests on).
- A validation criterion or threshold.
- Anything public or shared: a merge, a push, the website, a message to anyone.
- Anything that needs sudo, or touches a driver, the hardware or the machine's configuration.
- Spending Fable on work it was not assigned.

Everything else is a detail. A lower level decides a detail itself and says in its report what
it decided.

## 6. When to stop

A pass or the orchestrator stops and reports, rather than deciding, when:

- it meets a decision: anything that would change a requirement, an interface contract, the
  scope or the definition of done, or a choice between alternatives with different
  consequences that its prompt did not rank;
- a stop condition in its prompt is met;
- the records contradict a premise a prediction or a decision rests on;
- a round produces as many blocking findings as the round before, or reopens a closed one.

A report to Alex starts from the concrete picture: what happened, in plain words, one example,
then the choice with its consequences. A finding three levels of jargon deep is not a decision
he can make.

## 7. What blocks

Only three kinds of finding block a merge or force another round (Alex, 2026-10-09; the review
policy holds the detail):

1. a wrong computed result;
2. a wrong basis for a decision;
3. a load-bearing behaviour left untested.

Everything else is a suggestion, batched and fixed directly, with no further round. Record
keeping and wording are not reviewed at all.

## 8. Reports up

The orchestrator's report to the strategy chat gives: what was built, with the commits; the
checks and their counts; the predictions scored; the decisions it made itself; the ones it
escalated; the model feedback its threads raised; each pass's verified model; and anything
it found that the next level should know. The decisions it made itself
are listed so the level above can see where judgment was used.

## 9. Amending this charter

Alex amends it. Each change is dated in a history at the end. A level below that finds a rule
here wrong says so in its report and keeps following it until Alex changes it.

## History

| Date | Change |
|---|---|
| 2026-12-11 | Drafted by the strategy chat; accepted by Alex the same day. |
| 2026-12-14 | Alex: the model is the design and SYSTEM.md is retired; the strategy chat authors the model's design elements in its own worktree; threads build to the model and report model feedback; threads' models as found on 2026-12-12; Alex never starts threads. |
| 2026-12-18 | Prompt 119, which Alex ran: SYSTEM.md archived as `docs/archive/SYSTEM_2026-12-18.md` once the last migration slice landed; the row of section 3 points there. |
