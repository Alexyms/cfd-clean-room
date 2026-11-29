# Phase 6 Step 7, First Pass: the CUDA Toolchain, the Device Measured, and the Design (prompt 98)

**Date:** 2026-11-28
**Prompt:** 98 (`docs/prompts/cc-prompt-98-cuda-design.md`)
**Branch:** `phase6/cuda-design`
**Status:** done. (a), (b), (c) and (d) hold, (e) fails. ADR-018 Proposed, for Alex's decision.

This is the first pass of Phase 6 step 7 (`docs/PROJECT_PLAN.md`, Phase 6, the steps table;
ADR-017 decisions 3 and 5, sections A, C, G and H): the CUDA toolchain with its test, the device
measured, parity on the device measured, the CPU core profiled by grid, and ADR-018, the CUDA
design, Proposed. No kernel of the solver is ported in this pass, and nothing under `src/` or
`configs/` changes.

## The predictions

Set by the orchestrator in prompt 98, and committed alone before any run.

- (a) The elementwise block is bit for bit the CPU core's with `--fmad=false`, and differs in at
  least one value without it.
- (b) The device's `log` differs from the C library's by at least one unit in the last place on
  some captured input.
- (c) The fixed-order reduction on the device is bit for bit the host's.
- (d) The measured DRAM copy bandwidth is at least 180 GB/s, and FP64 throughput is at most a
  thirtieth of FP32's.
- (e) The CPU core's cost per cell in the march's two largest stages is higher on 320x120 than on
  160x60.

## How they are scored (the builder, before any run)

Every measurement is made under WSL2 on this machine (the RTX 4070 Laptop GPU, compute
capability 8.9, through the Windows driver), with the CUDA toolkit 13.3 called by its full path,
on mains power, the game and any local model server closed, the machine's state recorded before
and after each session. A device program is built for sm_89 by the toolchain of item 1. Every
device timing is the median of repeated runs after a warm-up, timed by CUDA events on the device,
the spread reported beside it. The records are written under `results/builder98/` (not
committed) and the tables generated from them by `docs/reports/probe98/tables98.py`, whose
`--check` regenerates them and compares.

- **(a).** The elementwise block is `scalar::limited_face_value`, the UMIST clamp of a QUICK face
  value. Its device form is a transcription in `core/cuda/` of the same expressions in the same
  order. Its inputs are the host's: the arguments the Python reference's `limited_face_values`
  received in a real run (the 320x120 dust release after the source's onset, the run's flow state
  taken from its run of record), and the planted values of the `cuda` test program (ties, signed
  zeros, a zero downstream difference, NaN and infinities among them). The device's outputs are
  compared with the CPU core's `scalar::limited_face_values` on the same inputs, bit for bit, in
  two builds of the device program: one with `--fmad=false` and one with nvcc's default
  (`--fmad=true`). Holds when the first build's outputs equal the CPU core's in every bit on every
  input, and the second build's differ from them in at least one value.
- **(b).** The device's `log`, `pow` and `exp` (CUDA's double precision functions) against the C
  library's, as the CPU core calls them (`elementary::log`, `elementary::power`,
  `elementary::exp`, linked into the host side of the probe program). The inputs are the
  arguments the turbulence model and the wall functions hand those functions in the reference
  replayed on prompt 94's captured calls (`results/builder94/captures/`): the logarithm's
  argument `E max(y*, y*_0)`, the cubes' bases `u_k` and `eta`, and the powers of `c_mu`, `k` and
  a speed; `exp` is called by the stopping rule alone, so its arguments (and the rule's own
  logarithms) are those of the rule in a reference flow solve. Per function and input set, the
  count of values that differ and the largest difference in units in the last place (the
  difference over the spacing of doubles at the C library's value). Holds when the device's `log`
  differs from the C library's by at least one unit in the last place on at least one captured
  input.
- **(c).** Two reductions on the device, each against the CPU core's on the same arrays:
  `reduce::blocked_dot` with a block a row of the cell field (each block's partial in
  `block_dot`'s order, the partials added to 0.0 in block order), and `reduce::pairwise_sum`
  (NumPy's pairwise order, its leaves summed apart and combined in the order of its tree). The
  arrays: captured fields of the 320x120 dust release and planted arrays of every length from 1 to
  300 and of the four grids' cell counts. Holds when both reductions equal the host's in every bit
  on every array. Each one's cost per call against a tree reduction on the device (CUB's
  `DeviceReduce::Sum` and a reduction by warp shuffles) is reported beside, not scored.
- **(d).** The DRAM copy bandwidth: a kernel that copies one array of doubles to another, each
  far larger than the L2 (512 MiB), the bytes read and written over the time. FP64 and FP32
  throughput: a kernel in which every thread runs fused multiply-adds (the `fma` function, which
  `--fmad` does not change) on independent chains, counted at two operations each, the dependent
  chain reported beside. Holds when the copy kernel's median is at least 180 GB/s and the FP64
  independent-chain throughput is at most a thirtieth of the FP32 one.
- **(e).** The CPU core's march, timed by stage in a probe build of the core (a copy of the
  checkout's core with timers added around the class step's stages; the core in `core/` is not
  changed), on the dust release from rest with `t_end` 20 s on 80x30, 160x60, 320x120 and 640x240,
  each grid's `mass_imbalance_tol` the base file's rule for it, one session, each grid alone. The
  stages are timed from the first chunk of the march that starts at or after the source's onset
  (10 s) to the end. A stage's cost per cell is its seconds over the class-steps and the cells.
  The march's two largest stages are the two with the largest share of the 320x120 march's timed
  seconds. Holds when both have a higher cost per cell on 320x120 than on 160x60. The implicit
  solve's cost per cell and sweep is reported beside, since the sweep count changes with the
  grid, and the timers' cost is measured against the unmodified core's march on the same window.

A failed prediction is a finding, recorded and scored as such.

## Results

Every number is in `docs/reports/probe98/tables98.md` (T0 to T15), which
`docs/reports/probe98/tables98.py` generates from the records in `results/builder98/`; its
`--check` regenerates the tables and compares them, and both modes refuse an absent record and
records whose commits differ in a file they were computed by. Every record was made at 25ef54a,
the probe's commit. `plants98.sh`, which made T2's record, is committed with this report and was
not changed after its run.

### The predictions scored (T0)

- **(a) HOLDS.** Under `--fmad=false` every limited face value the device computed is the CPU
  core's bit for bit, on the captured faces and on both planted sets; with nvcc's default
  contraction a share of the captured values differs (T7).
- **(b) HOLDS.** CUDA's `log` differs from the C library's by one unit in the last place on some
  captured arguments, and by no more (T8).
- **(c) HOLDS.** Both fixed-order reductions on the device, the core's blocked dot product by rows
  and NumPy's pairwise sum, are the host's bit for bit on every array (T9).
- **(d) HOLDS.** The copy kernel's bandwidth is above 180 GB/s in every session, and FP32 runs
  about sixty-four times faster than FP64 (T3, T5).
- **(e) FAILS.** On 320x120 the implicit solve costs more per cell per class step than on 160x60
  and the advective fluxes cost less, in both sessions (T11). The implicit solve's rise is its
  sweep count: per cell and sweep it costs less on 320x120 (T11).

### 1. The toolchain (T1, T2)

`CFD_CORE_CUDA` (OFF by default) enables CMake's CUDA language for `core/cuda/`: compute
capability 8.9 (`CMAKE_CUDA_ARCHITECTURES 89`), C++20, nvcc's host compiler set to the C++
compiler of the rest of the core. GCC 13.3 is inside 13.3's supported range: the toolkit's
`crt/host_config.h` refuses a GCC later than 15, and `core/CMakeLists.txt` refuses one at
configuration with the same bound, and a CUDA below 12 (no C++20). The flags that decide parity,
each written so that no later flag changes it silently:

- `--fmad=false`: no multiply and add contracted into one rounding, as `-ffp-contract=off` on the
  host. nvcc contracts by default.
- `--prec-div=true`, `--prec-sqrt=true`: IEEE round-to-nearest division and square root in single
  precision. Double precision is IEEE always.
- `--ftz=false`: single-precision subnormals kept. Double precision keeps them always.
- No `--use_fast_math`, which implies the opposite of all four.

The host side of a `.cu` file takes the project's host flags except `-Wpedantic`: nvcc's generated
host source carries GCC-style line markers, which `-Wpedantic` reports as an extension and
`-Werror` then refuses. The module's `.cpp` files, its test among them, keep it.

The module `cfdcore::cuda` (`core/cuda/include/cfdcore/cuda/device.hpp`, `core/cuda/src/device.cu`)
holds the device query and the elementwise operations the flags decide. Its GoogleTest program
(`core/cuda/tests/test_device.cpp`) runs under CTest with the label `cuda`. Each test compares the
device's result of an operation with the host's, bit for bit, on inputs for which the flag's other
setting would give a different result, and asserts that it would, so a test that cannot tell the
settings apart fails. Each test that needs the device skips with the runtime's reason where none is
found: with none visible five of the six skip, and the sixth, the refusal of arrays of different
lengths, runs on the host and passes (T2).
`scripts/build_core.sh` takes the option as `CFD_CORE_CUDA=ON`, with nvcc by its full path
(`CFD_CORE_NVCC`); the Python module is built without CUDA either way. CI's build is unchanged.

T2 lists each flag planted wrong in a copy of `core/`. Every single flag changed is caught.
`--use_fast_math` added after the four flags is not: nvcc keeps the flags written explicitly, so
none of the operations the test checks changes. What fast math would still change, the single
precision transcendental functions, the core does not call. `--use_fast_math` in place of the four
is caught.

### 2. The device (T3 to T6)

**DRAM and L2.** The copy kernel and `cudaMemcpy` move about the same bytes per second (T3).
Reading a working set many times inside one launch, the rate is about seven times DRAM's for every
set up to the L2's 32 MiB, falls between 32 and 48 MiB, and is DRAM's from 48 MiB on (T4). This is
decision 3's open question: every 2D field, and on 320x120 the arrays one class step reads (T13),
lie inside the L2, which serves them at about 1.6 TB/s.

The first form of this measurement, in a smoke run before the records, launched more blocks than
the device holds at once. The blocks ran in waves, each making all its passes over its own part of
the set, so at any moment the resident blocks touched about two fifths of it, and a 64 MiB set read
at the L2's rate. The probe of record launches exactly the resident blocks (T4's head).

**Arithmetic.** FP32 runs about sixty-four times faster than FP64 at full occupancy (T5). With one warp
per multiprocessor a dependent chain shows its latency. A multiply and an add written apart,
which `--fmad=false` keeps apart, run at half the fused rate. At prompt 84's count of operations (a
multiply and an add two) the device's FP64 balance against the L2 is about a tenth of an operation
per byte (T5). Every stage of prompt 84's count lies above that (`docs/reports/profile84.md`, T7),
so with its data in the L2 every 2D stage is bound on the device by FP64 arithmetic.

**Launches and transfers.** Under WSL2 a launch on a stream costs about 18 microseconds, a launch
the host waits for about 45, an idle stream's synchronisation under a microsecond, and a kernel
inside a CUDA graph under 3 (T6). A 320x120 field crosses the bus in 60 to 80 microseconds either
way, pinned or not (T6). Against the CPU core's class step on 320x120, about 1.6 milliseconds, and
the device's arithmetic for it, tens of microseconds at the unfused FP64 rate, the launches and the
host's waits decide the device's time as much as its arithmetic (ADR-018, point 3 and section F).

### 3. Parity on the device (T7 to T10)

**The elementwise block (T7).** The device's limited face value is a transcription of
`scalar::limited_face_value`: the same expressions in the same order. The captured set is the
reference's own `limited_face_values` calls on the 320x120 dust release after the source's onset,
taken in the reference's process, with the reference's result: the CPU core gives that result on
every face, and the device gives the CPU core's under `--fmad=false`. Under `--fmad=true` the
device fuses `c_c + 0.5 psi d_down` and `1 + 3 r`, and the captured values that differ do so
mostly by one unit in the last place and a few hundred by more (T7).

**The elementary functions (T8).** The arguments are the ones the reference hands `np.log`,
`math.log` and the cube's power when prompt 94's captured turbulence calls are replayed through it
(the wall functions' log law and `u_k`), the inlet's two powers, `c_mu**0.25`, and the stopping
rule's `np.log` and `math.exp` in the 80x30 dust release's flow solve from rest, which is the only
caller of `exp`. No capture uses RNG, so no `eta` cube was captured. The host's values are the CPU
core's `elementary` functions, the C library's. CUDA's `log` differs by one unit in the last place
on a few of the logarithms, its `pow` on a fifth of the cubes and on most of the inlet's `k**1.5`,
its `exp` on a few of the stopping rule's; none by more than one unit. The `--fmad=true` build
gives the same counts except on a few of the cubes.

**The reductions (T9, T10).** The device evaluates a plan built on the host from `reduce.cpp`'s
recursion: NumPy's pairwise tree over each block, its leaves (at most 128 terms, eight
accumulators) one per thread, its inner nodes level by level in one block, then the blocks' roots
added to 0.0 in block order by one thread. The blocked dot product takes a block per row; the
pairwise sum one block of the whole array. Both equal the CPU core's on all 2,106 arrays, the
captured 320x120 fields among them. Under `--fmad=true` the dot product's products fuse into the
accumulators and differ on a share of the arrays (T9). On a stream every reduction costs about a
launch pair; inside a graph the fixed-order dot product costs several times the tree of warp
shuffles and the pairwise sum over twice CUB's (T10). The tree reductions agree with the fixed
order only to rounding (T10's last columns). These fixed-order kernels are a first form, not tuned.

### 4. The CPU core by grid (T11 to T14)

The dust release from rest to 20 s on each grid, the release cut to end at 20 s (a scenario event
may not end after `t_end`; to 20 s the run is main's scenario's), under the core's copy with stage
timers (`probe98.timed_patches`), two sessions, each run alone in its own process.

**The march (T11).** The implicit solve is the largest stage on every grid and the advective
fluxes the second, together most of the class step. Per cell and class step the fluxes cost less
on each finer grid; the implicit solve costs more, by its sweeps, which rise with the grid, while
its cost per cell and sweep falls. The other stages are small on every grid.

**The flow solve (T12).** The pressure correction's cost per cell and outer iteration follows its
conjugate gradient iterations per outer iteration; per cell and CG iteration it falls from 80x30
to 320x120 and rises a little on 640x240. The momentum predictor's cost per cell is nearly flat to
320x120 and higher on 640x240. The turbulence update's cost per cell and outer iteration rises
from 160x60 to 320x120 and again, steeply, on 640x240. The flow solve's arrays were not counted as
T13 counts the march's, so this pass does not set the 640x240 rise against the caches. The core's chunk does not return the k and eps solves' iteration counts, so this
pass cannot say whether the rise is their iterations or the cost of each. The 640x240 flow solve
from rest stopped at `max_simple_iter` (15,000 outer iterations) without converging in both
sessions, so the run refused its march: 640x240 gives the flow solve's costs and no march.

**The caches (T13).** T13 counts the march's arrays from `core/include/cfdcore/transport.hpp` and
`scalar.hpp`, as prompt 84's T7 counted bytes from the code: what one class step reads, what a
step of five classes reads, and what is resident. One class step's reads fit in one core's 1 MiB
L2 on 80x30 and not on 160x60; a step of five classes' reads fit in the 16 MiB L3 Linux reports on
160x60 and not on 320x120. Neither boundary shows in T11: the costs per cell and sweep fall across
both. On this machine and these grids the working set against the caches does
not explain a rise of the march's cost per cell; the sweep count does. T13 is a count, not a
measurement of traffic.

**The timers' cost (T14).** The plain core and the timed core take the same march seconds on 80x30
and 160x60 within the sessions' spread, and stop every flow solve at the same outer count.

**Prompt 97's question.** Prompt 97 found the reference's wall time over the core's falling with
the grid (13, 9 and 6.8 on the three grids; `phase6_end_to_end.md`, T11) and asked where the core
gains less. T11 shows the core's march cost per cell flat or falling with the grid apart from the
sweeps, which both sides take alike; prompt 84 measured the reference's cost per cell falling two
to three times from 80x30 to 320x120 (`profile84.md`, T5) as Python's fixed cost per call is
spread over more cells. The ratio falls because the reference gets cheaper per cell on finer grids
and the core, with little fixed cost, does not, not because the core gets dearer. The two were
measured in different sessions, so this is a reading of both records, not a ratio measured here.

### 5. ADR-018

`docs/ADR/ADR-018-cuda.md` (Proposed) sets out the CUDA design from these measurements: what stays
resident (everything a run holds, the march first), the order of the stages, each stage's parity
kind on the device with a bit-for-bit path against the CPU core, the elementary functions, the
reductions, launches and device-side stops through CUDA graphs, the kernels' source shared with the
CPU core, the single precision plan of decision 5 and how a stage is measured for it, the per-step
sweep counts in the run file, the `cuda` backend value, and the step's prompts in order. Its six
questions are Alex's.

## Deviations and limits

- **The release cut at `t_end`.** The scenario file refuses an event that ends after `t_end`, so
  the profile's runs (to 20 s) and the face capture's run (to 15 s) end the release there. Up to
  `t_end` each is main's scenario.
- **640x240.** Its flow solve from rest does not converge within the base file's 15,000 outer
  iterations, so its march was not timed. Raising the cap (a flow-free key) was not tried: the
  solve's readings at the cap were not recorded, and whether it converges later or cycles is not
  known.
- **The k and eps iterations.** The core's chunk returns no per-outer count of the k and eps
  solves' iterations, so T12's turbulence update is not split by them.
- **The caches.** T1 gives the caches as WSL2's Linux reads them: 1 MiB of L2 per core and one
  16 MiB L3. The processor's own arrangement may differ (the builder understands this part to have
  two core complexes with L3s of their own); it was not read.
- **The launches** were measured under WSL2 only (ADR-017 decision 1); a native Linux system was
  not measured.
- **The machine's state.** Edge and the editor's language server were busy through the sessions
  (T15); no model server and no Java process ran. The device sessions agree with each other within
  a few per cent and the profile's two sessions within the spread T14 shows; no verdict rests on a
  ratio closer than that.
- **The fixed-order reductions** are a first form (one thread per leaf, one block for the tree),
  not tuned; T10 bounds their cost from above.
- **The toolchain commit was amended** once before the probe's commit, to write the flags'
  generator expression as one quoted argument (CMake warned of the old form); the flags and the
  compile lines are unchanged, and no record was made before it.
- **The device's single precision transcendental functions** are not tested by the toolchain
  test; the core calls none.

## For Alex

ADR-018's six questions (its last section): the bit-for-bit path first; the elementary functions
(a device form of the C library's algorithms, or CUDA's); the `cuda` backend while the port is
partial; the sweep counts in the run file as the step's first port prompt; single precision's
margin; and whether a native Linux measurement of the launches is wanted. Beside them, from this
pass: the 640x240 flow solve from rest does not converge within 15,000 outer iterations
(section 4), which matters if 640x240 is to be a benchmark grid of the CUDA step.
