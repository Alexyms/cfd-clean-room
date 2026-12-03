# Arm optimized-routines: the files the device's elementary functions are taken from

The device form of the C library's `log`, `exp` and `pow` (`core/cuda/src/elementary.cuh`, ADR-018
D, prompt 104) is a transcription of Arm's optimized-routines, the source of glibc's double
precision `log`, `exp` and `pow`, taken from Arm's repository and not from glibc's, whose licence is
the LGPL (Alex's answer 2 of 2026-11-29).

- **Repository:** https://github.com/ARM-software/optimized-routines
- **Commit:** `4be260a5117480382690c6d8c300bc784e927d76`, the release tag `v26.07`
  (committed 2026-07-29), fetched 2026-12-03.
- **Licence:** `MIT OR Apache-2.0 WITH LLVM-exception` (`LICENSE`, copied whole). The project uses
  the files under the MIT licence; the copyright notice and the SPDX line of each file are kept.

## The files

Copied byte for byte from `math/` at that commit, none of them compiled by the core's build:

| File | What the device form takes from it |
|---|---|
| `math/log.c` | `log`: the band about one with its polynomial, the table's reduction, the special cases |
| `math/exp.c` | `exp` and its `specialcase`, through `exp_inline` with no tail |
| `math/pow.c` | `pow`, its `log_inline`, its `exp_inline` and its `specialcase` |
| `math/pow_common.h` | `checkint`, `zeroinfnan`, `top12` |
| `math/math_err.c` | the overflow, the underflow, the division by zero and the invalid operation |
| `math/math_config.h` | the configuration (the table sizes, `HAVE_FAST_FMA`, `issignaling_inline`) and the data structures |
| `math/log_data.c` | `__log_data`: ln2, the polynomials and the table of `invc`, `logc` |
| `math/exp_data.c` | `__exp_data`: 1/ln2, the shift, -ln2/N, the polynomial and the table of 2^(k/N) |
| `math/pow_log_data.c` | `__pow_log_data`: ln2, the polynomial and the table of `invc`, `logc`, `logctail` |

The device's tables, `core/cuda/src/elementary_tables.cuh`, are generated from the three data files
by `docs/reports/probe104/tables_from_upstream104.c`, which compiles them as C with
`HAVE_FAST_FMA` set (as glibc's FMA build sets it) and prints each value's 64 bits; its `check`
mode compares them with the tables of this machine's C library in memory (all equal, the report's
section 1).

## What the transcription changes

The device form is the C code above written as CUDA device functions, with these changes, each
recorded in `elementary.cuh`:

- every multiply-add that glibc's FMA variant of the function fuses is an explicit `__fma_rn`, and
  no other is (the build's `--fmad=false`), since GCC fuses beyond Arm's explicit `fma` calls;
- errno and the floating-point exceptions are not set (`WANT_ERRNO`'s paths keep their values);
- the division by zero returns the infinity of its sign directly, since nvcc refuses a constant
  divisor of zero;
- the tables are words read by index, and `pow`'s table leaves out Arm's unused `pad` word.
