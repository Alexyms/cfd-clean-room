# Phase 6 Step 7, Third Pass: the Device's Run Object (prompt 100)

**Date:** 2026-11-29
**Prompt:** 100 (`docs/prompts/cc-prompt-100-device-run.md`)
**Branch:** `phase6/device-run`
**Status:** done. (a), (b), (d) and (e) hold, (c) fails.

This is ADR-018 K's third item: the machinery every later port step runs on, tested on planted
work. No stage of the solver moves to the device in this pass.

## The predictions

Set by the orchestrator in prompt 100, and committed alone before any run.

- (a) Every reduction plan is bit for bit the host's `reduce` on every planted array.
- (b) The graph's planted solve stops at the host-driven solve's and the CPU core's iteration count
  with every field bit for bit equal.
- (c) Its time per iteration on 320x120 is at most a third of the host-driven solve's that waits
  each iteration.
- (d) The shared face value is bit for bit prompt 98's transcription on all 763,600 captured faces,
  and the CPU core's parity tests pass unchanged.
- (e) No device memory is left allocated when the run object ends.

## How they are scored (the builder, before any run)

Every measurement is made under WSL2 on this machine (the RTX 4070 Laptop GPU through the Windows
driver), with the CUDA toolkit 13.3 called by its full path and the module rebuilt with
`CFD_CORE_CUDA=ON bash scripts/build_core.sh` before any run, on mains power, the game and any
local model server closed, the machine's state recorded before and after each session. Device
timings are medians of repeated batches after a warm-up, timed by CUDA events, the spread beside
them. The records go under `results/builder100/` (not committed); the tables are generated from
them by `docs/reports/probe100/tables100.py`, whose `--check` regenerates them and compares.

- **(a).** The plans: NumPy's pairwise sum of the first kind against `reduce::pairwise_sum`; the
  dot product in fixed blocks against `reduce::blocked_dot` with the same block, and the norm (the
  square root of a vector's dot product with itself in those blocks) against `std::sqrt` of it;
  the maximum (the largest magnitude, NaN when any value is NaN) against the host's form of it in
  `reduce`. The planted arrays: every length from 1 to 300 and lengths about the pairwise sum's
  boundaries above it (powers of two and multiples of 128 and of 8, each one either side) up to
  the four grids' cell counts, under blocks of 1, 7, 8, 17, 128, 129, a row and the whole length;
  terms that cancel over twelve decades; zeros of both signs; a NaN; infinities of both signs
  (alone and together); subnormals. Holds when every device result's bits equal the host's on
  every array and block, in the CTest test and in the probe's record, the result read back from
  the device after the plan ran inside a CUDA graph.
- **(b).** The planted solve: damped Jacobi sweeps of a five-point system on a 320x120 field
  with SOLID cells, to a bound on the residual's largest magnitude or a cap, its per-cell
  arithmetic one shared block function. Three solves of the same system from the same start:
  the graph's (a conditional while node whose flag a kernel sets from the device's maximum), the
  host-driven one (the same kernels, the stop read on the host after each iteration) and the CPU
  core's (the same block function walked by rows, the stop the OR of the cells' masks). Holds when
  the three take the same number of sweeps and their fields and residuals are equal in every bit,
  on the probe's system and on the CTest test's systems (a stop at the first iteration, one at
  the cap, and one between).
- **(c).** On the probe's 320x120 system: the device's seconds per iteration of the graph's solve
  against the host-driven solve that waits for the stop each iteration, both on the device's
  clock, over the whole solve divided by its iterations, the median of repeated solves. Holds
  when the graph's is at most a third of the other's. The host-driven launches with one wait at
  the end are reported beside, not scored.
- **(d).** The face value: `scalar::limited_face_value` itself, called by a device kernel, against
  prompt 98's transcription (`docs/reports/probe98/kernels98.cu`, linked unchanged into the probe)
  on T7's captured faces of prompt 98 (`results/builder98/inputs/`, 763,600 faces), compared bit
  for bit, the sign of a zero and the payload of a NaN counted; and the CPU core's parity tests
  (`tests/test_core_parity.py` and the other modules of the core's parity, with
  `NPY_DISABLE_CPU_FEATURES=X86_V4` and `CFD_CORE_REQUIRED=1`) and the CPU build's CTest, run on
  the rebuilt module. Holds when no captured face differs from the transcription in any bit and
  every parity test and CPU CTest test passes.
- **(e).** The device's free memory (`cudaMemGetInfo`) before a run object is made and after it
  ends, in a process that has made and ended one run object before, so that the runtime's own
  first allocations are outside the window. The run object holds its fields, its reduction plans'
  arrays and its graphs. Holds when the free memory after equals the free memory before, in the
  CTest test and in the probe's record.

A failed prediction is a finding, recorded and scored as such.

## Results

Every number is in `docs/reports/probe100/tables100.md` (T0 to T9), which
`docs/reports/probe100/tables100.py` generates from the records in `results/builder100/`; its
`--check` regenerates the tables and compares them, and refuses records whose commits differ in
a file they were computed by. The probe's records and CTest's were made at 776326c, the probe's
commit; the plants' at 689a6a8, which rewrote two device plants that the core's `-Werror` had
refused to build (see section 7); the Windows suite at 121e74c, whose Python sources are HEAD's.

### The predictions scored (T0)

- **(a) HOLDS.** Every plan is the host's `reduce` bit for bit on every planted array and every
  block, inside a CUDA graph (T1), and on each grid's timed arrays (T2).
- **(b) HOLDS.** The graph's solve, the host-driven solve and the CPU core's stop at the same
  sweep count on 320x120, with every bit of the field and the residual equal (T3); so do the
  CTest test's systems, a stop at the first sweep and at the cap among them.
- **(c) FAILS.** The graph's time per iteration is a little more than a third of the host-driven
  solve's that waits each iteration (T3, its last column). It is the committed rule's outcome
  on one session; the host-driven solve's own spread over its 11 solves is wide (T3), and
  Windows' Defender was busy when the session began (T9).
- **(d) HOLDS.** The shared face value is prompt 98's transcription bit for bit on all 763,600
  captured faces and on both planted sets (T4); the CPU core's parity modules and its CTest pass
  on the rebuilt module (T7).
- **(e) HOLDS.** The device's free memory after each run object ends is what it was before, to
  the byte, in every run (T5), and the CTest test that asserts it passes.

### 1. The run object and its layout

`cuda::device_run<D>` (`core/cuda/include/cfdcore/cuda/run.hpp`, `core/cuda/src/run.cu`) owns a
CUDA stream, one arena of device memory (one `cudaMalloc` of the bytes the caller sizes from
`carve_bytes`, `cell_field_bytes`, `face_field_bytes` and the plans' and the solve's
`arena_bytes`), a pinned host buffer of 64 words, and graph slots. Every array is carved from
the arena at set-up on a 256-byte line, so nothing is allocated in a step, and the destructor
frees the graphs, the pinned buffer, the arena and the stream. `device_layout<D>` carries
`layout<D>`'s cell counts, strides and face counts to a kernel; its `position` and `low_face`
are `layout`'s expressions, shared with the host. The CTest test checks, on 320x120, 7x5, 1x6,
6x1 and a 1D layout of 13, that each cell's position, high neighbour and low face per direction
computed on the device from those strides are the ones the host reads from the layout's own
lines; and that a cell field and each face field, holding random bits with zeros of both signs,
NaNs with payloads, infinities and subnormals, cross to the device and back bit for bit.

The error convention (CLAUDE.md, "Kernels"): a caller's programming error throws
`std::invalid_argument` (lengths that differ, an arena too small for a carve, a direction
outside 0 to D - 1, a graph slot not added or empty, an arena of no bytes); a CUDA error is a
`status`, `out_of_memory` for `cudaErrorMemoryAllocation` and `device_error` for any other, with
the runtime's number, its message and the call. The tests meet three: an arena of 16 TiB
(`out_of_memory`, error 2, `cudaMalloc`, and no run); a launch of 4,096 threads per block, which
13.3 names `cudaErrorInvalidValue` (1), not `cudaErrorInvalidConfiguration`, after which the run
goes on; and a kernel that writes through a null pointer, reported at the next synchronisation
as `device_error` 700, the run ending without a throw (in a child process of its own, gtest's
threadsafe death test, since the fault poisons the context).

### 2. The reductions

`cuda::reduction_plan` (`reductions.hpp`, `reductions.cu`) is ADR-018 E's set of components:
NumPy's pairwise sum, the dot product in fixed blocks, the norm, and the maximum, each built on
the host at set-up, carved from the run's arena, enqueued on its stream without a wait, and its
result left in a device double. The CPU core gains `reduce::max_norm`, the maximum's reference:
the largest magnitude, the quiet NaN where any value is a NaN whatever its sign and payload (so
that the result's bits do not depend on which NaN came first), formed as the core's stops form
their maxima. Its block loop vectorises under the project's flags (one loop by
`-fopt-info-vec`; the pairwise sum's loops are main's, three and five).

T1 gives each plan's comparisons on the planted arrays, T2 their time inside a graph against a
tree reduction's on the four grids. The sum and the dot product keep prompt 98's first form,
whose leaves are few threads on these grids, and cost more than the tree inside a graph; the
maximum is a tree itself (ADR-018 E, as built) and costs what the tree costs. The tree's sums
differ from the host's in the last bits on some grids (T2's last columns), as prompt 98's T10
found.

### 3. The graphs and the stop read on the device

The run object records a slot's graph on a key, the device arrays its work reads and writes,
and records it again when the key changes, since a graph replays the addresses it was recorded
with. The conditional while node works on CUDA 13.3 under WSL2 (an experiment before the build,
then every solve of the records), so the self-looping kernel was not needed and was not built.

The planted solve (`planted.hpp`, `planted.cpp`, `planted.cu`): damped Jacobi sweeps of a
five-point system on a 2D field with SOLID cells, `r = (b + sum_f G_f x_N) - a x` and
`x <- x + (omega r) / a`, to every |r| at most the stop, or to the cap. The system comes from a
seed (conductances in [0.5, 1.5), the diagonal 1.2 to 1.6 times their sum, one cell in twenty
SOLID). Its per-cell arithmetic is `planted::residual` and `planted::update`, marked shared. The
CPU core's solve walks rows in blocks (lanes.hpp), the end cells apart on a row of zeros, its
stop the OR of the cells' masks. The device's runs one cell per thread with its own indexing, its
stop the maximum plan's result against the stop, which holds exactly when no mask is set. Its
graph is a start kernel, a while node whose body is the sweep, the maximum plan and the stop's
kernel (which counts the sweep and sets the node's flag), then the one copy into the output.

Two defects of the first build were caught by its own tests before the records. A graph takes
its kernels' arguments by value when it is recorded, and the first form passed omega, the stop
and the cap as arguments: the test at the cap, which solves a second system on a graph recorded
on the first, read the first system's cap. The three are now read from device memory, which
`upload` writes. And a stop's flag read one iteration late leaves the field's bits as they are,
since the stop holds again on the same iterate: the stop's kernel now counts its runs, and the
tests require the residuals formed to be the sweeps plus one.

T3 gives the three drives' times per iteration on 320x120. The graph's is about half the
host's launches with one wait at the end and a third of the host-driven solve that waits each
iteration, a little more than the third (c) asks. With four kernels in the body (the sweep, the
maximum's two and the stop's) at about 3 microseconds a kernel in a graph (prompt 98's T6), the
launches are about 12 of the graph's per-iteration microseconds; the rest is the kernels' work
on 38,400 cells and the while node's own cost per iteration, which this pass did not separate.

### 4. The shared block functions

`CFDCORE_SHARED` (`lanes.hpp`) is `__host__ __device__` under nvcc and empty otherwise. It marks
`lanes::mask_of`, `keep` and `select`, `scalar::np_minimum`, `np_maximum` and
`limited_face_value`, `device_layout`'s helpers and the planted solve's. `std::bit_cast` is
refused in device code without nvcc's experimental `--expt-relaxed-constexpr`, so `keep` and
`select` use `CFDCORE_BIT_CAST`: `std::bit_cast` on the host, as before, and the builtin it is
made of in nvcc's device pass. The first form, a function `bits_as` always inlined, changed no
operation but moved GCC's register allocation and alignment in 64 of the CPU core's 811
functions; with the macro, every function of the CPU build's object code is main's but the new
`max_norm` and `block_dot`, whose instructions are main's with one padding instruction after its
last jump, before `max_norm` (T6). The CPU core's two timed kernels give the same results before and after, and
times inside each other's spread (T6).

`cuda::limited_face_values` (`faces.hpp`, `faces.cu`) calls `scalar::limited_face_value` one
face per thread. It replaces prompt 98's transcription, which stays in `docs/reports/probe98/`
as that pass's record and is linked unchanged into this probe to be compared (T4).

Not shared, and why: `lanes::masks_where_not` throws `std::invalid_argument`, which device code
cannot, and is set-up code on spans; `lanes::for_each_block` is the host's walker, and the device
has its own indexing (ADR-018 G (1)); the class step's helpers (`residual_at`, `outside_stop`,
the flux's face values and stencils) are in `scalar.cpp`'s anonymous namespace, which no other
file reaches, and moving them to a header with the mark is the class step's port (ADR-018 K, 4).
`std::fabs` compiles in device code as it is.

### 5. The tests

GoogleTest under CTest, label `cuda` (`core/cuda/tests/`): 30 tests, the toolchain's seven of
prompt 98 and 23 new. `test_run.cpp`: the round trip; the layout on the device; the memory
returned when a run ends (the free memory equal before and after, in a process that made and
ended one run first); a graph recorded again when its arrays move; the three CUDA errors and
the programming errors. `test_reductions.cpp`: every plan on every length from 1 to 300 and
about the boundaries above it to the four grids' cell counts, seven planted arrays and seven
blocks, each in a graph; the dot product by rows outside a graph, with the control that the
rows' order shows; an empty array; the programming errors. `test_planted.cpp`: the graph's, the
host-driven and the CPU core's solves bit for bit on 320x120, 13x7, 1x9 and 9x1, and solves
launched past the stop; the stop at the first sweep and at the cap (and a cap of 0); a NaN that
no stop meets; a graph replayed twice with the same bits and recorded once; a graph recorded
again when its output moves, the old output left as it was. `test_faces.cpp`: the shared face
value against the CPU core's on the 20,736 planted special values and on 262,144 smooth faces,
and the refusals. The CPU build's CTest gains four tests of `reduce::max_norm`. T7 gives the
suites: CTest with CUDA on under `scripts/build_core.sh`, the parity modules on the rebuilt
module, and the whole Windows suite.

### 6. Section 0, carried from prompt 99 (check 99b)

`room_fingerprint` (`scripts/compare_runs.py`) hashes the whole `transport` and `particles`
sections beside the room's geometry: `cfl_number`, `diffusion_tol`, `max_diffusion_iter`,
`leftover_share` and `conservation_limit` among the first's keys, the classes' sizes and the
properties their physics reads in the second. The sections are hashed whole, not the five keys
alone, as the check asked the key to err strict: the advection scheme and the turbulent Schmidt
number set the step too. `PRODUCT_ROOM` is now the five product scenarios' fingerprint (they
share both sections, at `cfl_number` 0.4); the base file at 0.1 has another and reads
unmeasured, and the base file set to 0.4 is the product setting, which pins the step as what
separates them. Tests: the five scenarios at three grids; the base file at its own
`cfl_number`, alone and paired with a scenario; each of the keys, a class's size, a sixth class
and the density moving the fingerprint. The bitwise flag of the sweep counts already compared
the steps and the cap flags as well as the counts; tests now pin each dataset, beside a test of
a difference equal to its bound and one of fewer sweeps counted as flips. Test 99 S2's four
plants are each caught by its own new test, and three plants of the fingerprint's sections are
caught (T8).

### 7. The planted defects (T8)

The prompt's eight, and five of the builder's: a stride per direction swapped; the low face
found by the cell count; a pairwise split one element off; the blocks' sums added from the last;
a maximum that drops a NaN; a maximum that returns the NaN it met; the while node's flag read one
iteration late; the device's west neighbour of a row's first cell read from the cell before it;
a graph not recorded again when its arrays move; the arena not freed; every CUDA error read as a
device error; and the shared mark dropped from `np_maximum` and from `lanes::keep`. T8 names the
tests, or the build's error, that caught each. The two dropped marks are meant to fail the build:
nvcc refuses a device call of a host function, which is what makes a dropped mark a failed build
and not a silent copy. In the first run of the plants, two others were caught by the build too,
for the wrong reason: the maximum's NaN plant left `quiet_nan_bits` unused and the graph's plant
left its `key` unused, and `-Werror` refused the build before a test ran. Both were rewritten to
use the name (689a6a8) and run again with the rest, and the tests catch them.

## Deviations and limits

- **(c)'s time is one session's.** The graph's per-iteration time is steady across its 11 solves;
  the host-driven solve's is not (T3). The smoke run before the records, on the same kernels but
  before the solve counted its residuals, gave a ratio under a third. The verdict is the
  committed rule's on the record; it is reported with its spread and not settled by a second run.
- **The maximum's first form** (one block over the whole array) was replaced by a tree before the
  records, when a smoke run showed it cost three tree reductions on 320x120 and made the graph's
  solve slower than the host's launches. A maximum is exact in any order, so the change moves no
  bit.
- **No binding.** The run object has no Python binding in this pass; its statuses are read by the
  C++ tests and the probe. The binding's exception of the core's own for a device status comes
  with the first stage on the device.
- **The planted solve is not a stage of the solver.** It shows the graph, the stop on the device
  and the shared functions on planted work; the class step's Jacobi solve, with its leftover's
  acceptance, is the next port's.
- **The plans' cost.** The sum and the dot product keep prompt 98's untuned form; on these grids
  they cost more than a tree inside a graph (T2). Tuning them without changing their order is
  open.
- **The CPU timings** are of two kernels; the object comparison is what settles the CPU build's
  speed, since its code is main's but for the new function.
- **The predictions' text** named "the host's `reduce`" for the maximum, which `reduce` did not
  hold; `reduce::max_norm` was added as that reference, as section "How they are scored" says.

## For Alex

- Prediction (c) fails by three thousandths of the third on the record (T3), the host-driven
  solve's spread wide. The graph's own cost per iteration, about 39 microseconds for a
  four-kernel body on 38,400 cells, is more than its launches explain; whether the rest is the
  while node's cost per iteration under WSL2 was not separated in this pass.
- `PRODUCT_ROOM` now holds the whole transport and particles sections, so any change of either
  in the scenarios' files, even one that leaves one flip's effect as it was, takes the middle
  tier's explanation away until the effects are measured again.
