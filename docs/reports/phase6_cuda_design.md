# Phase 6 Step 7, First Pass: the CUDA Toolchain, the Device Measured, and the Design (prompt 98)

**Date:** 2026-11-28
**Prompt:** 98 (`docs/prompts/cc-prompt-98-cuda-design.md`)
**Branch:** `phase6/cuda-design`
**Status:** predictions committed before any run.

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
