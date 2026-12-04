# Phase 6 Step 7, Seventh Pass (first half): the Elementary Functions and the Momentum Predictor on the Device (prompt 104)

**Date:** 2026-12-03
**Prompt:** 104 (`docs/prompts/cc-prompt-104-device-elementary.md`)
**Branch:** `phase6/device-elementary`
**Status:** built; (a) to (d) hold. The suites, the plants and the probe's records are in T0 to T9.

This is the first half of ADR-018 K's seventh item: a device form of the C library's `log`, `exp`
and `pow`, taken from Arm's optimized-routines and tested bit for bit against this machine's C
library (ADR-018 D, Alex's answer 2), and the CPU core's momentum predictor on the device, bit for
bit (ADR-018 C). Nothing under `src/` or `configs/` changes, and the `cuda` backend's stage list
does not change: the predictor is wired with the rest of the flow solve in the next prompt.

## The predictions

Set by the orchestrator in prompt 104 (2026-12-03), and committed alone before any run.

- (a) The device's `log`, `exp` and `pow` equal this machine's C library bit for bit on every
  captured, planted and random argument.
- (b) Every block of the device's momentum predictor equals the CPU core's bit for bit on every
  planted input.
- (c) All 40 captured predictor calls equal the CPU core's bit for bit.
- (d) A predictor call on 320x120, on a device kept busy, is at least three times faster than the
  CPU core's, same session.

## How they are scored (the builder, before any run)

Every test, run and timing is made under WSL2 on this machine (the RTX 4070 Laptop GPU through the
Windows driver), with the CUDA toolkit 13.3 called by its full path, the module rebuilt with
`CFD_CORE_CUDA=ON bash scripts/build_core.sh` before the runs, and the `cuda` tests run with
`CFD_REQUIRE_CUDA=1`. "This machine's C library" is the one the WSL2 processes load (Ubuntu 24.04's
glibc), called through the CPU core's `elementary::log`, `elementary::exp` and
`elementary::power`, as the CPU core calls it. The tables are generated from the records by
`docs/reports/probe104/tables104.py`, whose `--check` regenerates them and compares.

"Bit for bit" compares the 64 bits of every value, the sign of a zero among them. The one
exception is ADR-018 C's rule of round 1 of prompt 103: where both values are NaNs they are equal,
whatever their sign and payload bits, since the device's arithmetic writes its own NaN where the
host's writes another. The tables count those NaN pairs apart, so that the rule hides nothing.

- **(a).** Each function of the device form against the C library on the same arguments, in one
  process: prompt 98's captured arguments (`results/builder98/inputs/`, T8's seven sets: the
  turbulence model's logarithms and cubes, `c_mu**0.25`, the inlet's square and `k**1.5`, the
  stopping rule's logarithms and exponentials); planted arguments (zeros of both signs, the
  subnormals at both ends and between, one and its neighbours, the largest and the smallest
  normals, both infinities, NaNs of both signs and several payloads, the negative numbers, every
  power of two over the exponent range, the arguments about each function's thresholds (the
  logarithm's band about one, the exponential's overflow and underflow bounds and its tiny
  arguments, the power's integer and half-integer exponents, negative bases with integer
  exponents, a base of one and an exponent of zero), and the cube's bases over the whole range the
  model meets, from 1e-12 to 1e8 by a fixed ratio); and at least 10^8 random doubles per function,
  drawn with a uniform exponent over the whole range and a uniform mantissa and sign (for `pow`, at
  least 10^8 random pairs with the base so drawn and the exponent drawn over a band about one that
  keeps most results finite, and at least 10^8 random bases for each of the model's exponents 3,
  1.5, 2 and 0.25). Holds when every value of every set equals the C library's. A function that
  differs on any argument fails (a) and stops there (the prompt's rule), with the count and the
  first differing arguments recorded.
- **(b).** The device's predictor against the CPU core's on the same inputs, in the `cuda`
  GoogleTest file of this pass and in its parity module (`tests/test_core_cuda_momentum.py`): u*,
  v* and the two diagonals of `predict`; each component's neighbour coefficients, diagonal and
  source as `equations` leaves them (the source at the unknowns, where it is read); and
  `stencil_viscosity`. The planted rooms: the scalar path (no viscosity field), a fixed eddy
  viscosity field, a field with a wall viscosity on the stencil, a moving lid and resting walls,
  zero-gradient edges, obstacles (one cell, a block, one beside a domain edge, two a cell apart),
  vents whose faces the sweeps keep, one sweep and several (odd and even counts), and grids from
  2x2 up, odd and even sides. Holds when every output of every planted case equals the CPU core's.
- **(c).** Prompt 92's 40 captured calls (`results/builder92/captures/`, ten from each of the
  80x30 product room, the 80x30 vents room, the 40x40 cavity and the Annex 20 room) handed to the
  CPU core's `MomentumPredictor2` and to the device's, built from the same arguments, in one
  process. Holds when, in all 40, u*, v*, a_P of u and a_P of v are equal. A difference is recorded
  at its first place (the call, the output, the face) and stops the pass.
- **(d).** `predict` on the arguments of the first outer iteration of a solve warm-started from the
  stored 320x120 product state (prompt 92's timing call, with its eddy viscosity and wall
  viscosity), the CPU core's and the device's in one process, alternated in rounds. The device's
  call of record is on arrays resident on the device, its inputs already there and its outputs
  left there, as the next prompt's resident flow solve will call it: one graph launch and the
  host's wait for it. The call with the arguments' and outputs' crossings is timed beside it and
  recorded, not scored. The device is held busy for at least a second before each timed set
  (ADR-018 F, round 1 of prompt 100; check 103b), and its clocks are read through each timed set by
  `nvidia-smi` sampling them, the state of the machine (mains power, the processes running) recorded
  with it. Holds when the CPU core's median time per call is at least three times the device's in
  every round.

## Results

Every number is in `docs/reports/probe104/tables104.md` (T0 to T9), which
`docs/reports/probe104/tables104.py` generates from the records in `results/builder104/`; its
`--check` regenerates the tables, compares them, and refuses a record made at another commit than
its group's. The code and its tests are 5d793da's (the predictor) and dd6009d's (the functions);
the probe's records (the library, the functions, the replay and the three timings) were made at
2f3e0c6, which adds the probe alone. The plants of record (T7) were made at 7138bdb, after three
corrections of the plants' runner alone, each a commit of its own; the two earlier records are
kept and the tables do not read them. The first (`results/builder104/plants_first/`, at 778142f)
had three predictor plants that left an operand unused, which `-Werror` refuses, so that they
tested nothing; c48757f rewrites them to clear the mask that chose the operand, adds the deep net
and two plants. The second (`plants_second/`, at c48757f) is void: the runner copied `core/`
keeping the checkout's file times, so ninja took the first run's last plant (the relaxation
term's products reordered) for current and built it into the control and every plant until a
plant edited `momentum.cu` again; the control failed, as it must when a plant is in it. 7138bdb
copies with new times, so the copy is rebuilt whole, and the control of record passes every net.
The suites were run at the commit T8 names.

### The predictions scored (T0)

- **(a) HOLDS.** The device form of `log`, `exp` and `pow` equals this machine's C library bit for
  bit on every one of prompt 98's captured arguments, on every planted argument of the `cuda`
  CTests, and on every random argument of ten sets of 10^8 (T4, T9), with every pair of NaNs
  counted apart and no other kind of difference (ADR-018 C's rule). CUDA's own functions fail the
  same sets (the CTest `TheSetsTellCudasOwnFunctionsFromTheCLibrarys`). Five of the nine planted
  defects of the device form fail the tests; four change no result any test or random set reaches
  (T7, section 3), and for those sites the disassembly (T3), not the tests, is the evidence.
- **(b) HOLDS.** Every output of the device's predictor equals the CPU core's on every planted room
  of the CTests and the parity module: u*, v*, both diagonals, each component's four neighbour
  coefficients and its source at the unknowns, and `stencil_viscosity` (T9). Every planted defect
  of the predictor fails both (T7).
- **(c) HOLDS.** All 40 of prompt 92's captured calls equal the CPU core's in every output, and
  their 30 `stencil_viscosity` calls too (T5). No difference was found, so the stop the prompt
  names did not arise.
- **(d) HOLDS.** In every round of three runs the CPU core's call takes more than three times the
  device's resident call (T6). The call with the arguments crossing to the device and the outputs
  back, timed beside it and not scored, is about twice as fast as the CPU core's (T6).

### 1. The C library's functions on the device

**Which routines this machine calls (T1).** The WSL2 processes load Ubuntu 24.04's glibc 2.39,
whose `libm.so.6` exports `log`, `exp` and `pow` (version `GLIBC_2.29`) as small wrappers: each
sets `errno` where its result calls for it and jumps through a PLT slot to the variant an IFUNC
resolver chose when the library was loaded. The resolvers' disassembly shows four choices, in
order: the variant built for FMA where the processor has FMA and AVX2, FMA4's, AVX's, and SSE2's.
`variants104.c` reads the slots at run time: on this processor, which has FMA and AVX2, all three
point at the FMA variants (T1). The CPU core calls these through `elementary.cpp`'s calls of
`std::log`, `std::exp` and `std::pow`, and NumPy at x86-64-v3 the same wrappers.

**Where they fuse (T3).** glibc builds the FMA variants from Arm's sources with `-mfma`, so
`HAVE_FAST_FMA`'s paths are taken (`r = fma(z, invc, -1.0)` in place of the table of `chi` and
`clo`), and GCC fuses a multiply into the add or subtract that reads it wherever its contraction
pass may. Arm's sources ask for one fused operation in `log`, none in `exp` and three in `pow`;
the variants hold 23, 9 and 21 (T3). Each of those instructions was read in the disassembly
(`results/builder104/libm/variants.txt`), matched to the expression it computes, and written as
an explicit `__fma_rn` in the device form with the instruction's address beside it in
`core/cuda/src/elementary.cuh`. Every other operation rounds on its own, as the build's
`--fmad=false` keeps it. One product GCC left unfused, and the device form leaves it so: in the
special case of `exp` and of `pow` where the result is subnormal (`specialcase` with k < 0),
`scale * tmp` is read twice, the second time in the branch for `|y| < 1`, and GCC's contraction
works within a basic block. The device's SASS has as many `DFMA` as the variants have fused
instructions, once the 17 of a division and the 18 of a reciprocal are set apart (`log` holds one
division, its invalid operation; `pow` one division and the reciprocal 1 / x^2; T3).

**The source, its licence and its tables (T2).** The device form transcribes Arm's
optimized-routines at the release `v26.07` (commit `4be260a5`), whose `math/log.c`, `exp.c`,
`pow.c` and their helpers are the code glibc's are built from, under `MIT OR Apache-2.0 WITH
LLVM-exception`; the project takes them under MIT. The nine files taken and the licence are
copied byte for byte into `core/cuda/third_party/optimized-routines/` (their git blobs are
upstream's), with a README of the commit and of what the transcription changes: the fused
operations made explicit, no `errno` or exceptions, a division by zero written as the infinity
it gives. No line of glibc's source was read or taken. The tables are generated, not typed:
`tables_from_upstream104.c` compiles Arm's three data files as C with `HAVE_FAST_FMA` set and
prints each value's 64 bits as `core/cuda/src/elementary_tables.cuh`; its `check` mode compares
every value with the tables the loaded library's variants read, at the offsets the disassembly
shows, and all 1,059 are equal (T2).

**The tests (T4, T9).** The `cuda` CTest file `core/cuda/tests/test_elementary.cpp` compares the
device form with the CPU core's `elementary` functions on planted arguments (zeros of both signs,
subnormals, one and two thousand of its neighbours, the edges of `log`'s band about one, every
power of two, the edges of each table's subintervals, the bounds of `exp`'s tiny arguments, its
special case, its overflow and underflow, dense runs through the special case's range, `pow`'s
special exponents and bases, negative bases with integer exponents, results near the overflow and
in the subnormal range, subnormal bases, the model's four exponents on bases from 1e-12 to 1e8)
and on several million random ones; one test shows that CUDA's own `log`, `exp` and `pow` differ
from the C library on its sets, so that equal results are not a sign of sets too easy to tell
anything apart. The probe's `elementary104` compares prompt 98's seven captured sets and ten
random sets of 10^8 each (T4): the sets that draw every exponent field reach every special case,
`exp_finite` and `pow_band` keep most results finite and not trivial, and the four sets of the
model's exponents put every base through the cube, `k^1.5`, the square and `c_mu^0.25`.

### 2. The momentum predictor on the device

**The kernels.** `cuda::momentum::predictor` (`core/cuda/include/cfdcore/cuda/momentum.hpp`) is
built from what the CPU core's predictor is built from: it builds the CPU core's predictor beside
itself, so its refusals are the CPU core's, and copies that predictor's set-up (every weight,
width, conductance, mask and edge condition) to the device once. A call, per component in the CPU
core's order, is four kinds of kernel, one element a thread: the fluxes through the rows of cells
(the conductance, the mass flux and its two upwind coefficients, the QUICK minus upwind flux with
the obstacles' boundary form, form b's stress flux), the fluxes through the rows of corners (the
corner viscosity from the harmonic means and their mean along s, the wall stencil's viscosity
where it is given, the conductance, the mass flux, the deferred correction with the domain edges'
values and the obstacles' walls, the stress flux), the equations of every unknown (the four
neighbour coefficients, the diagonal, a Dirichlet edge's value into the source and a
zero-gradient edge's coefficient out of the diagonal, the source with the stress source, the
pressure and the relaxation term), and one kernel a Jacobi sweep, a vent's face kept. The CPU
core forms each row of fluxes as its walk over the rows of unknowns reaches it and keeps two; the
device forms every row first and then every unknown, which reads the same values. Two of the CPU
core's choices by row are one form on the device with the same bits: the obstacles' boundary
form of the deferred correction is applied on every row (a selection whose mask is clear returns
its other operand bit for bit), and every sweep writes the domain-edge faces of its iterate with
the input's values, which the CPU core copies once into each iterate.

A call is one CUDA graph of 2 (3 + sweeps) kernels, recorded once for each kind of call (with or
without a viscosity field, with or without the wall stencil's viscosity) on arrays resident on
the device: `upload` puts a call's arguments there, `launch` replays the graph without a wait,
`download` reads u*, v* and the diagonals, and `predict` is the three in turn. The next prompt's
resident flow solve calls `launch` on arrays it keeps there. The binding is
`_cfdcore.DeviceMomentumPredictor2`, with `MomentumPredictor2`'s arguments and refusals.

**Shared or transcribed (ADR-018 G).** Transcribed (option 2): each element's expression is
written again in `core/cuda/src/momentum.cu`, beside the name of the CPU core's block function it
comes from. The CPU core's momentum blocks are row walkers whose operands come through
`along`, `low_side` and `high_side` on pointers per row and per direction; sharing their
expressions would mean rewriting them around per-element helpers, a change to the CPU core's
vectorised loops (`phase6_momentum.md`, T7) that this pass did not make or measure. This follows
the orchestrator's decision for the pressure correction (ADR-018 G, 2026-12-02): the two copies
are held together by the bitwise tests, and the plants show those tests fail when one changes
(T7). No file of the CPU core's library changed in this pass.

**The tests (T5, T9).** The `cuda` CTest file `core/cuda/tests/test_momentum.cpp` compares every
output of `predict`, `equations` and `stencil_viscosity` with the CPU core's on planted rooms (a
box with walls at rest; a stretched room with a moving lid; zero-gradient edges; obstacles of one
cell, a block, cells on a domain edge and two a cell apart; vent faces the sweeps keep; one, two,
three, ten and eleven sweeps; grids from 2x2 up and an 80x30 room), under each of the four kinds
of call, and the resident call on new arguments with one recording. The parity module
`tests/test_core_cuda_momentum.py` uses `test_core_momentum.py`'s planted inputs on prompt 87's
meshes, the vents' and the shelf's (flows over fourteen decades among them), its planted edges
and vents, its small grids of every row length, and calls of every kind on one predictor, then
the refusals; where prompt 92's captures are on the machine it replays them too, as the probe
does (T5).

**The time (T6).** On 320x120 the device's resident call is several times faster than the CPU
core's, in every round of three runs, the device held busy for a second before each of its sets
and its SM clock at its boost through each (T6); the CPU core's sets read the idle clock in the
first round of each run and the boost clock in the other twelve rounds, the device's sets
preceding them. The device's own time of the call by CUDA events is close to the host's (T6b), so the
host's launch and wait add little. The call with the crossings, which the next prompt removes, is
about twice as fast as the CPU core's. Where the device's time goes among its kernels was not
measured.

### 3. The planted defects (T7)

`plants104.py` builds each plant in a copy of `core/`, runs the nets against it, and undoes it; a
control with no edit runs first and passes every net. The nets are CTest's `Elementary*` and
`DeviceMomentum*` tests; for a plant in the functions, `elementary104` on prompt 98's captured
sets and on a million random arguments of each function, and where none of those differs the
probe's random sets of the plant's function at 10^8 each (the deep net); for a plant in the
predictor, the parity module and the replay of prompt 92's calls with the plant's module.

Every kind of defect the prompt names is planted (T7): in the functions, a contraction the
library does not make (two sites), a missing one (three sites), a table entry changed (three
entries) and a cube by products; in the predictor, a coefficient's direction swapped, the wall
stencil dropped and a sweep reading the iterate it writes, with six more of the builder's (an
obstacle's form, the far wall, an edge's value, a vent face, the harmonic mean beside a SOLID
cell, the relaxation term's order). Every predictor plant fails CTest and the parity module. One of them, the relaxation term's products in another order, passes the replay:
prompt 92's calls all ran at an under-relaxation of 0.5, where the relaxation factor is 1 and the
order cannot show; the planted rooms at 0.7 catch it. In the functions, five plants fail the
tests: the subnormal range's product fused where GCC leaves it apart, the result's fused
multiply-add left apart, an entry of `log`'s table and a scale of `exp`'s, and the cube by
products. Three of them differ on the captured sets too (the result's fused multiply-add left
apart, the scale of `exp`'s and the cube by products); the other two differ on the random sets of
a million arguments and on no captured set (T7). Four change no result in any test, captured set or random set, the deep net's
two to six sets of 10^8 included:

- **`exp_table_entry`**, the last bit of a tail word of `exp`'s table. The tail is a correction
  near the result's last unit; its own last bit is about 2^-53 of that unit.
- **`log_missing_contraction`**, `kd * Ln2lo` rounded before it joins `lo`. `Ln2lo` is ln 2's
  last bits, about 10^-13 of `Ln2hi`, so the product's rounding is about 10^-13 of a unit in the
  last place of the result, whatever the exponent k.
- **`exp_missing_contraction`**, `InvLn2N * x` rounded before the shift that rounds it to an
  integer. The two give another integer only where the product lies within a unit in its last
  place of a half-integer, at most about one argument in 10^11 on the finite range, and then the
  result is formed from the next table entry and may still be the same.
- **`pow_extra_contraction`**, `hi` formed from the exact product `r ar` instead of the rounded
  `ar2`. `lo4` is formed from the same `ar2` and carries `hi`'s error, so `hi + lo4` is the same
  sum either way and only the split between the two parts moves.

For the three sites of fusion among them a test cannot tell the fused form from the unfused: the
device form fuses `kd * Ln2lo` into `lo` and `InvLn2N * x` into the shift as the library does,
and rounds `r ar` on its own as the library does, by the disassembly (T3), whose count of fused
operations the device's SASS matches; the table is the library's value for value (T2). An argument that separates any of
them would have to be constructed, not drawn; none was sought in this pass.

### 4. The suites (T8)

CLAUDE.md's rule for a change under `core/`: the build of record with CUDA on and `-Werror`
(`CFD_CORE_CUDA=ON bash scripts/build_core.sh`), CTest whole and its `cuda` label under
`CFD_REQUIRE_CUDA=1`, and the device's four parity modules under `CFD_REQUIRE_CUDA=1`, then the
whole suite on WSL2 and on Windows, all at da53c27, the commit of the report's first text, whose
code is 5d793da's (T8). No test fails; the skips are the suites' own (on Windows, the modules that
need the compiled core, the new one among them).

## Deviations and limits

- **The device form is this machine's C library's, not every C library's.** It equals glibc 2.39's
  FMA variants. A process on a processor without FMA and AVX2 calls another variant, whose results
  differ from these in the last bit on some arguments; another glibc may carry other changes. The
  CPU core keeps calling the system library (Alex's answer 2), so on such a machine the CPU core's
  results would move and the device's would not. The device is compared with the CPU core on the
  machine of record only (ADR-018 D), and CI has no device.
- **Rounding modes, errno and exceptions.** The device form is tested in round-to-nearest, the only
  mode the solver runs in. It sets no `errno` and raises no floating-point exception; no caller in
  the core reads either.
- **A NaN's bits.** Where the C library returns a NaN the device returns its own; the tests compare
  whether a value is a NaN, by ADR-018 C's rule, and count the pairs (T4).
- **`DeviceMomentumPredictor2` refuses a wall viscosity given for one pair and not the other.** The
  CPU core's C++ interface takes them per pair; the reference's `wall_mu` holds both or is
  `None`, and the binding reads it so. The device records a graph per kind of call, a wall
  viscosity for both pairs or for neither.
- **`MomentumPredictor2.coefficients` also returns the source** (`"source"`), read at the
  unknowns, so that the parity module compares it; the CPU core's binding otherwise reads its
  arguments as before (`read_momentum_arguments`, shared with the device's binding).
- **The predictor runs on two directions only**, as the pressure correction on the device does.
- **The timing's CPU core call is timed in C++** (`time_cpu`, the CPU core's predictor the
  device's builds beside itself, on the same arguments) and the device's resident call too
  (`time_calls`), so that neither carries the binding's allocation of its outputs; the call with
  the crossings is timed from Python.
- **No step needed `sudo`.**

## For Alex

1. **ADR-018 D's option (1) holds.** The device form of the three functions is bit for bit this
   machine's C library on every set, so the turbulence update and the stopping rule can be ported
   as blocks of the first kind, and the fallback to CUDA's functions at level 1's 1e-12 is not
   needed. The next prompt builds on it unless you decide otherwise.
2. **The predictor's kernels are transcribed**, as the pressure correction's are, under the same
   rule for changes under `core/`.

## Files

- `core/cuda/src/elementary.cuh`, `core/cuda/src/elementary_tables.cuh` (generated),
  `core/cuda/src/elementary.cu`, `core/cuda/include/cfdcore/cuda/elementary.hpp`,
  `core/cuda/tests/test_elementary.cpp`, `core/cuda/third_party/optimized-routines/` (the files
  taken, the licence, the README).
- `core/cuda/include/cfdcore/cuda/momentum.hpp`, `core/cuda/src/momentum.cu`,
  `core/cuda/tests/test_momentum.cpp`; `core/cuda/tests/test_kernels.cu` and `.hpp` (CUDA's own
  functions, for the test that tells them apart); `core/CMakeLists.txt`.
- `core/python/bindings.cpp`: `DeviceMomentumPredictor2`, `read_momentum_arguments`,
  `MomentumPredictor2.coefficients`'s source; `tests/test_core_cuda_momentum.py`;
  `.github/workflows/ci.yml` (the module named in the core job).
- `docs/reports/probe104/`: `probe104.py`, `plants104.py`, `elementary104.cpp`, `division104.cu`,
  `variants104.c`, `tables_from_upstream104.c`, `CMakeLists.txt`, `run104.sh`, `tables104.py`,
  `tables104.md`.
- `results/builder104/` (untracked): the records, the disassembly, the plants' records and the
  scripts that made them.
