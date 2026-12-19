# CFD Clean Room Simulation -- Claude Code Project Configuration

## Project Overview

Read `docs/CHARTER.md` first.

Computational Fluid Dynamics engine built from scratch in Python (with a compiled C++ core) simulating clean room airflow and contamination transport. Finite Volume discretization, incompressible Reynolds-averaged Navier-Stokes closed by the standard k-epsilon model with scalable wall functions (laminar for the validation cases that set no turbulence section), Eulerian multi-class particle transport with gravitational settling. Alert monitoring layer for contamination detection and sensor placement analysis.

**This is a portfolio project. Code quality, readability, and professional engineering practices matter as much as functionality.**

---

## Language & Runtime

- **Primary language:** Python 3.12+
- **Performance-critical code:** C++20 (the core library, `core/`), called through a nanobind module; CUDA C++ at the Phase 6 CUDA step (ADR-017)
- **Virtual environment:** `.venv/` in project root on Windows; under WSL2 for the compiled core, `~/.venvs/cfd_clean_room` on the Linux file system (`CFD_LINUX_VENV` overrides it), built by `scripts/setup_linux_env.sh`, because the `C:` mount has no file modes (ADR-017 A). WSL2 runs write their run files on the Linux file system and copy each finished file into `results/`, where the reports read it. Always activate before running or installing anything.
  After pulling a change under `core/`, rebuild with `bash scripts/build_core.sh` (with `CFD_CORE_CUDA=ON` where the device is wanted) before a run: the installed `_cfdcore` is the last build's, and a run or a test reads that one, not the sources.
- **Package management:** pip with `requirements.txt` for runtime dependencies, `requirements-dev.txt` for dev/test dependencies.

---

## Project Structure

```
cfd_clean_room/
├── src/                    # All Python source modules
├── core/                   # C++ core library, its tests and its binding; CMake
├── configs/                # YAML configuration files
├── tests/                  # Validation and unit tests
├── scripts/                # Simulation runners, visualization
├── results/                # Simulation output (gitignored)
├── benchmarks/             # Harness records (results.jsonl), committed: the baselines the rebuild is measured against
├── docs/                   # Architecture docs, ADRs, the archived system doc, review policy
├── .github/workflows/      # CI/CD and code review automation
├── CLAUDE.md               # This file
├── pyproject.toml          # Ruff config, project metadata
├── requirements.txt        # Runtime dependencies
├── requirements-dev.txt    # Dev dependencies (ruff, pytest, etc.)
└── README.md
```

---

## Python Coding Standards

### Formatting

Use `ruff` for all formatting and linting. Run before every commit:

```bash
ruff format .
ruff check . --fix
```

If `ruff check` reports errors that `--fix` cannot resolve, fix them manually before committing.

### Configuration

Ruff configuration lives in `pyproject.toml`. Do not override ruff settings with inline comments (`# noqa`) unless there is a documented reason in the comment itself. Example of acceptable suppression:

```python
# noqa: E501 -- equation readability is more important than line length here
long_equation = (rho_p * d_p**2 * g * cunningham_correction) / (18 * mu)
```

### Type Hints

Full type hints on all functions, methods, and class attributes. No exceptions.

```python
# Yes
def settling_velocity(self, size_class: int) -> float:

# Yes -- complex types use the modern syntax
def solve_timestep(
    self,
    C_k: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
    size_class: int,
    dt: float,
    v_ext: np.ndarray | None = None,
) -> np.ndarray:

# No -- missing return type
def settling_velocity(self, size_class: int):

# No -- using Any as a cop-out
def process_results(self, data: Any) -> Any:
```

Use `np.ndarray` for numpy arrays. If a function accepts or returns arrays with specific shapes, document the expected shape in the docstring, not the type hint.

### Docstrings -- NumPy Style

Every public class, method, and function gets a docstring. Private helpers (`_name`) get a docstring if the logic is non-obvious.

```python
def settling_velocity(self, size_class: int) -> float:
    """Compute Stokes settling velocity with Cunningham slip correction.

    Uses the Stokes drag law corrected for slip at small particle sizes.
    Valid for Re_p << 1 (Stokes regime), which holds for all particle
    sizes in the clean room operating range.

    Parameters
    ----------
    size_class : int
        Index into the configured particle sizes array (0-4).

    Returns
    -------
    float
        Terminal settling velocity in m/s. Positive downward.

    Notes
    -----
    v_s = (rho_p * d_p^2 * g * C_c) / (18 * mu)

    where C_c is the Cunningham slip correction factor.
    """
```

For classes, the docstring goes on the class, not on `__init__`:

```python
class ParticlePhysics:
    """Compute size-dependent particle transport properties.

    Provides settling velocity, Brownian diffusion coefficient,
    Cunningham slip correction, and deposition velocity for each
    configured particle size class.

    Parameters
    ----------
    config : SimConfig
        Simulation configuration containing particle sizes,
        density, and fluid properties.
    """

    def __init__(self, config: SimConfig) -> None:
        ...
```

### Naming Conventions

| Element | Convention | Example |
|---------|-----------|---------|
| Modules | `snake_case` | `solver_staggered.py`, `time_integration.py` |
| Classes | `PascalCase` | `StaggeredSolver`, `ParticlePhysics` |
| Functions/methods | `snake_case` | `compute_residual`, `apply_velocity_bc` |
| Constants | `UPPER_SNAKE_CASE` | `BOLTZMANN_CONSTANT`, `GRAVITY` |
| Private methods | `_leading_underscore` | `_pressure_correction_step` |
| Local variables | `snake_case` | `cell_type`, `settling_vel` |
| Physics variables | Short names acceptable when standard | `u`, `v`, `p`, `rho`, `mu`, `dt`, `dx`, `dy` |
| Size class index | `k` or `size_class` | -- |
| Array indices | `i`, `j` for grid; `n` for time | -- |

Physics shorthand (`u`, `v`, `p`, `rho`, `mu`, `C_k`, `dx`, `dt`) is acceptable and preferred in solver code where it matches standard notation. Always define the variable in the docstring of the function where it first appears.

### Imports

Group imports in this order, separated by blank lines:

1. Standard library
2. Third-party packages
3. Project modules

```python
import ctypes
from pathlib import Path

import numpy as np
import yaml

from src.config import SimConfig
from src.mesh import Mesh
```

Never use wildcard imports (`from module import *`).

---

## Writing Style

Applies to all human-readable text: docstrings, comments, commit messages, documentation, README, ADRs, and PR descriptions.

### Avoid AI Writing Patterns

This project will be read by engineers evaluating the author's ability. Text that reads like AI-generated output undermines that goal. Specifically:

**Do not use:**
- Em dashes. Use commas, periods, parentheses, or rewrite the sentence.
- Unicode symbols in prose (arrows, bullet characters, check marks, etc.). Use plain ASCII in comments and docs.
- "Leverage", "utilize", "facilitate", "streamline", "robust", "comprehensive", "cutting-edge", "state-of-the-art", "delve into", "it's worth noting that", "importantly"
- Filler hedging: "It should be noted that", "As mentioned previously", "In order to"
- Rhetorical questions as transitions
- Exclamation points in technical writing
- Sycophantic openings: "Great question!", "That's a really interesting point"

**Do use:**
- Short, direct sentences.
- "Use" instead of "utilize". "Build" instead of "architect" (as a verb). "Show" instead of "demonstrate".
- Hyphens (-) for compound modifiers (e.g., "size-dependent") and in CLI flags. Double hyphens (--) for long-form flags only.
- Plain language. If a simpler word works, use it.

### Comments

Comments explain *why*, not *what*. The code shows what happens. The comment explains the reasoning.

```python
# Yes -- explains a non-obvious choice
# Cunningham correction matters below 1 um where continuum assumptions break down.
# Above 1 um the correction is ~1.0 and has no practical effect.
correction = cunningham_slip_correction(d_p, mean_free_path)

# No -- restates the code
# Calculate the Cunningham slip correction
correction = cunningham_slip_correction(d_p, mean_free_path)
```

### Docstrings

Docstrings describe the contract: what the function accepts, what it returns, and any assumptions or limitations. Keep the one-line summary genuinely brief. Put physics context in the Notes section, not the summary.

```python
# Yes
def settling_velocity(self, size_class: int) -> float:
    """Compute Stokes settling velocity with Cunningham slip correction.

    Parameters
    ----------
    ...
    """

# No -- summary is a paragraph
def settling_velocity(self, size_class: int) -> float:
    """This function computes the terminal settling velocity of a
    particle in the Stokes regime, taking into account the Cunningham
    slip correction factor which accounts for non-continuum effects
    at small particle sizes.

    Parameters
    ----------
    ...
    """
```

---

## C++ Coding Standards

### Files

- All compiled sources live in `core/` (ADR-017 A): one header per module in `core/include/cfdcore/`, one source per module in `core/src/`, the module's GoogleTest file in `core/tests/`, and the nanobind module alone in `core/python/`. The CUDA step's kernels go in `core/cuda/`.
- CMake builds the library `cfdcore` (no Python dependency), the binding `_cfdcore` and the tests. Builds go out of source, never into the checkout.

### Style

- C++20. Function and type names `snake_case` inside a namespace per module. Example: `cfdcore::pressure`, `cfdcore::scalar`.
- No allocation inside a step: every array is allocated when a run or an interval is set up.
- Every public function documents its parameters, units and array shapes in a comment above it.
- Compile with `-Wall -Wextra -Wpedantic -O2 -ffp-contract=off -march=x86-64-v3`. Fix all warnings.
  `-march=x86-64-v3` (2026-11-20) is AVX2 by a name every compiler reads the same, so the build
  runs on any x86-64 processor from about 2015 on, where `-march=native` would tie it to the
  processor it was built on. `-march=native` is not used, and `-ffp-contract=off` stays, so no
  multiply and add fuse.

### Kernels

A kernel is the arithmetic of one pass over a field. Its form was fixed by measurement
(`docs/reports/phase6_scalar_perf.md`); `core/include/cfdcore/lanes.hpp` holds its parts. The
block is eight cells, a whole number of vectors at every width (four doubles under
`-march=x86-64-v3`).

- Walk a field by its rows, the lines along direction 0. Another direction enters as pointers
  to other rows, never as a stride in the inner loop or a transposed copy.
- Write a row's arithmetic once, as a block function: a template on a cell count N whose loop
  runs N times, taking `lanes::cells<N>` first, called through `lanes::for_each_block`. Inputs
  arrive in a struct of pointers that the row's walker receives by value; outputs are parameters
  qualified `CFDCORE_RESTRICT`; a helper a block calls is `CFDCORE_INLINE`. An output overlaps no
  input, and the header of every function that writes one says so.
- No test of position and no branch on a cell's data inside a block. A row's end cells and a
  field's edge rows run the same block function on operands that hold the boundary's value. A
  condition is a `lanes::mask` and a choice is `lanes::select` or `lanes::keep`; a SOLID or held
  cell is computed and masked.
- Keep a block's pointers few: read a cell's neighbours along the row either side of the cell's
  own pointer, not through a pointer each.
- A flag a stop reads is the OR of the cells' masks; a maximum is kept per cell of a block and
  combined after the walk; a sum a stop or a budget reads goes through `reduce` in the
  reference's order.
- A kernel that is mostly choices (the limited QUICK face value) is a block when a choice is
  one instruction, as under `-march=x86-64-v3`, and was a loop of one element at a time under
  the x86-64 baseline, where a choice is three. Measure both forms under the project's flags,
  keep the faster, say in the kernel's comment which and why, and time the kernel again after
  any change of flags.
- Each element's operations and their order are the reference's. Passes are fused only where
  each element's operations keep their order.
- A kernel copies into its output once per call at most. It copies no field to pad it, per sweep
  or per iteration, or to hand it from one pass to the next. No allocation in a step: scratch is
  allocated once on a layout.
- An exception (`std::invalid_argument`) for a caller's programming error that no run can meet,
  such as a block of zero or two arrays of different lengths; a status for a condition a run can
  meet, which the binding raises as an exception of the core's own, carrying its numbers;
  the Python side maps it to the reference's exception (ADR-017 B).
- No barrier or warp operation after an exit or branch that can differ across the threads it
  names (prompt 105b). A `__syncthreads()` is reached by every thread of the block or by none; a
  shuffle or vote names the whole warp (`0xffffffff`, never `__activemask()`), every lane calls
  it, and a lane with no element brings the identity. A word one block of a kernel writes is not
  read by another block of the same launch, except by the last block to finish (a fence and a
  counter, `detail::last_block`); a decision that several blocks read is written by a kernel
  launched before theirs.
- A helper that the CPU core and the device both call is marked `CFDCORE_SHARED`
  (`core/include/cfdcore/lanes.hpp`), written after `CFDCORE_INLINE`, and calls only helpers so
  marked. A mark dropped is an nvcc error where a kernel calls the helper, and only a warning
  (#20011-D or #20014-D) where another marked helper does, so the build refuses it under
  `-Werror` alone (`CFD_CORE_WERROR=ON`, which `scripts/build_core.sh` sets and a bare
  `pip install ./core` does not); without it the build passes and the `cuda` tests fail. Read a
  device change's tests from a build under `-Werror`.
- After changing a kernel, read the compiler's vectorisation report (count loops, not report
  lines), run the parity tests and time the kernel against the build of the commit before. Time
  the device only after it has been held busy for at least a second: the first fraction of a
  second after it has idled runs a graph's solve about one and a half times slower (ADR-018 F).

### Interface Contract

The core receives arrays and scalars. It has no knowledge of:
- The configuration file (parameters arrive in setup structs and as scalars)
- The boundary segments' names or types: their per-face data are derived in Python and handed in, and the core applies them inside the step, since the step is resident (ADR-017 decision 2)
- File I/O, logging, or error reporting to the user (an error returns a status, which the binding raises as a core exception and the Python side maps to the reference's; the binding imports nothing from `src`)

An illustration of the form, not a signature of record:

```cpp
namespace cfdcore::scalar {

// Advective flux of one particle class through the faces normal to one direction:
// QUICK's face value bounded by the UMIST limiter (ADR-011 C).
//
// dir:    the direction, 0 to D - 1
// c:      the class field, one value per cell, row-major, particles per m^3
// u_face: the velocity normal to the faces, m/s, one value per face in `dir`
// area:   the face areas per unit depth, m, one value per face in `dir`
// flux:   output, particles per s per unit depth, one value per face in `dir`
void advective_flux(int dir, std::span<const double> c, std::span<const double> u_face,
                    std::span<const double> area, std::span<double> flux);

}  // namespace cfdcore::scalar
```

---

## Configuration

### Single Source of Truth

All simulation parameters live in YAML configuration files under `configs/`. No hardcoded physical constants, grid sizes, solver parameters, or threshold values in source code.

Physical constants (Boltzmann constant, gravity, standard air properties) are defined once in a dedicated constants section of the config or as module-level constants in a single `constants.py` file. They are never duplicated across modules.

If you find yourself typing a number that isn't 0, 1, or 2 into solver code, it should probably be in the config.

### Config Validation

`config.py` validates all parameters at load time. Missing keys, out-of-range values, and type mismatches raise clear errors immediately, not when the solver hits them 10 minutes into a run.

---

## Testing

### Framework

Use `pytest`. All test files in `tests/`. Test file naming: `test_<module>.py`.

Tests are organized into three tiers. All three tiers must pass before a PR is merge-ready.

A test never asserts a hash or bitwise value recorded on another machine (BLAS and the platform change the last bits); a bitwise claim compares two computations made in the same process, and the hashes of record are checked by the harness.

The parity tests of the blocks that call `log` or `pow` (the turbulence model and the wall functions) run with `NPY_DISABLE_CPU_FEATURES=X86_V4`, as CI's core job sets it, so that NumPy calls the C library as the core does; without it they skip, or fail under `CFD_CORE_REQUIRED=1` (ADR-017 G).

The CUDA module's tests (CTest label `cuda`, built with `CFD_CORE_CUDA=ON` and run on the machine of record, not in CI) skip where no device is found; under `CFD_REQUIRE_CUDA=1` that skip is a failure, so a device wrongly reported absent cannot leave CTest green (ADR-018).

Until the cause of a context's death on a shared device is found (prompt 105b, test S6), a `cuda`
run whose record matters runs alone on the device, and an error 719 (`unspecified launch failure`)
in a test log is a rerun, not a catch. Processes that share the device draw the driver's event 13
("Graphics FECS Exception") from nested conditional nodes without any wrong result; a context
died twice in a day of shared runs, once with "SKEDCHECK22_INVALIDATE_ACTIVE_QMD failed".

A `cuda` run through `scripts/run_scenario.py` takes the device's lock (`src/device_lock.py`) and
runs the scenario in a child in a session of its own, which it resumes from the last checkpoint
after an error 719, at most twice (prompt 107). Ctrl-C reaches the runner alone, which passes it
on: the child ends at the end of its current core call, leaving a run file that `--restart`
continues bit for bit, and is killed if it is still running 30 s later or at a second Ctrl-C at
any time after the first. The device's flow solve is one core call, so an interrupt in it waits
for the whole solve (up to 20.5 s on 320x120, test 108): a solve longer than 30 s is killed, not
ended, and its file restarts from what it holds. Ctrl-Z stops the runner and not the child, which
runs on and holds the lock. On Linux the child ends with its runner (`PR_SET_PDEATHSIG`), so a
runner killed outright leaves no process holding the lock (prompt 108).

A `compute-sanitizer` run of a planted defect runs alone on the machine (no other session's
work), with a timeout of at most 60 s, and a plant that deadlocks the device is avoided where a
plant that does not will show the same thing (prompt 106b: Windows stopped with bugcheck 0x154
during test 106 while planted defects ran under the tools, one having hung twice; the link is
suggested by the timing, not shown). The tools run with `--destroy-on-device-error kernel`, which
keeps the context through the graph-driven tests under WSL2, and a report is sorted by its
evidence, not its kind (`docs/reports/probe106/tables106.py`).

CI has no device (ADR-017 A), so a green CI says nothing of the CUDA module. Any change under `core/` therefore runs, before its pull request merges, the build with `CFD_CORE_CUDA=ON`, CTest's `cuda` label under `CFD_REQUIRE_CUDA=1` and the device's parity modules (`tests/test_core_cuda_*.py`) under `CFD_REQUIRE_CUDA=1`, and its report gives the three counts. The orchestrator's check and the review confirm them.

### Tier 1: Unit Tests

Every module gets unit tests that verify individual functions and classes in isolation. These test correctness of logic, error handling, edge cases, and interface compliance. They do not require a running simulation or interaction between modules.

Examples:
- `config.py`: rejects missing keys, out-of-range values, wrong types, malformed YAML
- `mesh.py`: correct cell counts, cell classification, neighbor lookup at boundaries and corners, degenerate grid dimensions
- `particles.py`: returns correct types, handles edge-case diameters, zero-division guards
- `boundary_staggered.py`: raises on unrecognized boundary types, applies BCs to correct cell faces
- `monitor.py`: alert fires at exact threshold, no false positives below threshold, handles empty sensor list
- `scenarios.py`: event activation at correct times, event expiration, overlapping events

Mark unit tests with `@pytest.mark.unit`:

```python
@pytest.mark.unit
def test_config_rejects_negative_viscosity() -> None:
    """SimConfig raises ValueError when fluid viscosity is negative."""
```

### Tier 2: Integration Tests

Integration tests verify that modules interact correctly. Data flows through multiple modules in the correct format and produces reasonable outputs. These catch interface mismatches, dtype errors, and shape incompatibilities that unit tests miss.

Examples:
- Config loads and initializes Mesh without errors
- Mesh produces arrays that the NS solver accepts (correct shape, dtype, memory layout)
- NS solver output feeds into transport solver without shape or type errors
- Transport solver output feeds into alert monitor correctly
- Full timestep loop (NS solve, transport solve for all size classes, monitor update) runs without error
- C solver produces identical results to a pure NumPy reference implementation

Mark integration tests with `@pytest.mark.integration`:

```python
@pytest.mark.integration
def test_ns_output_feeds_transport_solver() -> None:
    """NS solver velocity fields are accepted by transport solver without error."""
```

### Tier 3: Validation Tests

Validation tests verify physical correctness against analytical solutions and published benchmarks. These are the phase gates from the development plan (VAL-001 through VAL-009). They assert quantitative pass/fail criteria as defined in the Validation Test Matrix.

Mark validation tests with `@pytest.mark.validation` and reference the VAL ID:

```python
@pytest.mark.validation
def test_poiseuille_flow_val001() -> None:
    """VAL-001: Poiseuille flow -- L2 error < 1% vs analytical parabolic profile."""
```

### pytest Configuration

Configure markers in `pyproject.toml`:

```toml
[tool.pytest.ini_options]
markers = [
    "unit: Unit tests -- isolated function and class behavior",
    "integration: Integration tests -- module interaction and data flow",
    "validation: Validation tests -- physics verification against analytical solutions",
]
```

### Running Tests

```bash
# Run all tests
pytest tests/ -v

# Run by tier
pytest tests/ -v -m unit
pytest tests/ -v -m integration
pytest tests/ -v -m validation

# Run a specific validation test
pytest tests/test_poiseuille.py -v

# Run with coverage
pytest tests/ --cov=src --cov-report=term-missing
```

---

## Phase Completion Reports

Each development phase concludes with a structured report generated in `docs/reports/`. Reports are partially automated (test results, coverage metrics) and partially written (scope changes, implementation decisions, lessons learned). The report serves as the phase gate evidence package.

### Report Location and Naming

```
docs/reports/
    phase1_foundation_report.md
    phase2_navier_stokes_report.md
    phase3_transport_report.md
    phase4_scenarios_report.md
    phase5_alert_system_report.md
    phase6_visualization_report.md
```

### Report Template

Each report follows this structure:

```markdown
# Phase N Completion Report: [Phase Name]

**Date:** YYYY-MM-DD
**Phase Gate Verdict:** PASS / FAIL
**Branches Merged:** list of PRs merged in this phase

## Scope

### Planned
Reference the development plan. List planned deliverables and validation gates.

### Delivered
What was actually built. Note any additions or removals from the original plan.

### Deferred
Anything planned but moved to a later phase, with rationale.

## Test Results

### Unit Tests
- Tests run: N
- Passed: N
- Failed: N
- Skipped: N

### Integration Tests
- Tests run: N
- Passed: N
- Failed: N

### Validation Tests
| ID      | Description          | Criterion         | Result | Value   |
|---------|----------------------|-------------------|--------|---------|
| VAL-00X | [name]               | [pass criterion]  | PASS   | [actual]|

### Coverage
- Line coverage: N%
- Branch coverage: N%
- Uncovered modules or functions: list any gaps and why they exist

## Implementation Decisions

Document any decisions made during implementation that were not
anticipated in the development plan. Each entry follows the ADR format:
what was decided, what alternatives existed, why this choice was made.

If a decision warrants a formal ADR, add it to docs/ADR/ and reference
it here.

## Deviations from Architecture

List any changes to module interfaces, data flow, or configuration
schema that differ from the development plan. For each deviation:
what changed, why, and the model feedback it raised.

## Lessons Learned

Brief notes on what went well and what was harder than expected.
These inform planning for subsequent phases.
```

### Automated Report Data

The CI pipeline collects the following automatically on phase completion:
- pytest results in JUnit XML format (`pytest --junitxml=reports/results.xml`)
- Coverage report (`pytest --cov=src --cov-report=json:reports/coverage.json`)
- List of merged PRs and commit hashes for the phase

The human-written sections (scope changes, implementation decisions, lessons learned) are filled in manually before the report is committed. The report itself is committed to `main` as the final action of the phase, with commit message `docs: add phase N completion report`.

### Phase Gate Criteria

A phase passes its gate when:
1. All planned validation tests for that phase pass
2. All unit and integration tests pass (not just the new ones)
3. No ruff errors
4. Coverage does not decrease from the previous phase
5. The system model validates with no error or warning, its generated views are current
   (`views --check`), and its reconciliation with the code and the test run is green
6. The completion report is filled out and committed

---

## Version Control

### Branch Naming

Format: `<category>/<short-description>`

| Category | Use |
|----------|-----|
| `phase1/`, `phase2/`, etc. | Development work within a specific phase |
| `feature/` | Cross-phase features or enhancements |
| `fix/` | Bug fixes |
| `docs/` | Documentation-only changes |
| `ci/` | CI/CD and automation changes |
| `refactor/` | Code restructuring without behavior change |

Examples:
- `phase1/particles-module`
- `phase1/mesh-generation`
- `phase2/ns-solver-simple`
- `fix/boundary-corner-cells`
- `ci/code-review-action`
- `docs/adr-update-turbulence`

### Commit Messages -- Conventional Commits

Format: `type: concise description`

| Type | Use |
|------|-----|
| `feat:` | New functionality |
| `fix:` | Bug fix |
| `test:` | Adding or modifying tests |
| `docs:` | Documentation changes |
| `refactor:` | Code restructuring, no behavior change |
| `perf:` | A change made for speed, results unchanged, with the measurement that justifies it |
| `chore:` | Project maintenance, dependency updates |
| `build:` | Build system, compilation, Makefile changes |
| `ci:` | CI/CD workflow changes |

Rules:
- Lowercase type prefix, colon, space, then description.
- Description starts with a verb: "add", "fix", "implement", "update", "remove".
- No period at the end.
- Keep the first line under 72 characters.
- Reference the module or component: `feat: implement Cunningham correction in particles module`
- Reference validation IDs when relevant: `test: add Poiseuille flow validation VAL-001`

### Pull Requests

All code reaches `main` through pull requests. No direct commits to `main`.

PR title follows the same Conventional Commits format as the primary commit.

PR description should include:
- What changed and why
- Which phase/validation case this relates to
- Any open questions or known limitations

Review and test happen before the pull request is opened, each in a fresh
Claude Code session that did not build the branch:

1. `/cfd-review NN` (`.claude/commands/cfd-review.md`) reviews the branch
   against prompt NN and the policy below, and writes `docs/prompts/review-NN.md`.
2. `/cfd-test NN` (`.claude/commands/cfd-test.md`) tests the branch's claims by
   the method each names, and writes `docs/prompts/test-NN.md`.
3. If either finds a Critical or Bug, a builder-fix pass adds commits to the
   same branch, and the review and test run again.

A round that finds at least as many findings as the round before it stops for a
decision instead of starting another fix pass. Findings about work the branch
does not contain yet are prospective: they go to a GitHub issue, not into the
fix pass. The pull request is opened after the last round, and the review and
test reports are posted on it as its record. Both passes apply the policy
below, which is imported here so every session in this repository reads it as a
project rule.

@docs/REVIEW_POLICY.md

### What Gets Committed

**Always committed:**
- Source code, tests, configs, documentation
- `requirements.txt`, `requirements-dev.txt`, `pyproject.toml`
- CI workflow files
- C++ and CUDA sources, headers and CMake files (`core/`)

**Never committed (add to `.gitignore`):**
- `.venv/` (the WSL2 environment is outside the checkout)
- `results/` (simulation output)
- `__pycache__/`, `*.pyc`
- `*.so`, `*.dylib`, `*.o`, `*.pyd` and build trees (compiled artifacts -- built locally or in CI)
- `.DS_Store`
- IDE-specific files (`.vscode/` settings, but `.vscode/extensions.json` is ok)

---

## Architecture Rules

These rules enforce the design decisions documented in the Architecture Decision Records (ADRs) in `docs/`. The code review system checks compliance with these rules.

### Centralized Configuration

No simulation parameter may be defined in more than one location. All parameters flow from YAML config through `SimConfig` to consuming modules. If a module needs a value, it receives it from config or from a parent module that received it from config.

**Violation example:** A solver module defines `rho = 1.2` as a local default.
**Correct:** The solver receives `config.rho` at initialization.

### Interface Contracts

Module boundaries are defined by the interface contracts in the development plan. Changes to a module's public interface (adding/removing/changing function signatures) require:
1. Asking for the change in the report's "Model feedback": the strategy chat changes the
   model's items and interfaces (charter, section 4)
2. Updating all calling modules once the model holds the change
3. Noting the change in the PR description

### Extension Point Preservation

The transport equation's external force field interface (`v_ext` parameter) must remain in the solver even though it is unused in v1. Do not remove it to "clean up" unused parameters. It is an architectural decision (ADR-007), not dead code.

### Separation of Concerns

- C code handles computation only. No I/O, no config parsing, no boundary logic.
- Python handles orchestration: config loading, boundary conditions, time stepping coordination, output, monitoring.
- The alert monitor reads concentration fields but never modifies them.
- Scenarios modify boundary conditions and source terms but never touch the solver internals.

### No Cross-Module State Mutation

Modules do not reach into other modules' internal state. Data flows through function arguments and return values. If module A needs data from module B, B provides it through a public method, not by exposing internal arrays.

---

## Pre-Commit Checklist

Before committing, verify:

1. `ruff format .` produces no changes
2. `ruff check .` reports no errors
3. `pytest tests/ -v` passes all existing tests
4. No hardcoded parameters in solver code
5. All new functions have type hints and docstrings
6. Commit message follows Conventional Commits format
7. Branch name follows the naming convention
