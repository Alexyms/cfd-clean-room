// The loop style of the core's kernels (prompt 89; CLAUDE.md, C++ Coding
// Standards): what a kernel is written with so that the compiler turns a row
// of cells into vector instructions under the project's flags, and so that
// every value stays the reference's bit for bit.
//
// A kernel walks its field by rows, the lines along direction 0, which are
// contiguous in memory (layout.hpp). The arithmetic of a row is written once,
// as a block function: a template on a cell count N whose loop runs exactly N
// times. `for_each_block` calls it with N = `width` over the row's whole
// blocks and with N = 1 over the cells left, so both run the same expressions.
// GCC at -O2 vectorises a loop only when its trip count is a constant, which
// a block of `width` cells gives it and a loop to a row's length does not.
//
// A block function reads its inputs through a struct of pointers and writes
// through parameters qualified CFDCORE_RESTRICT: a promise that no input
// overlaps an output, without which the compiler must assume every store
// changes the next load and keeps the loop scalar. The caller owns that
// promise.
//
// A block function has no branch on a cell's data. A condition is a `mask`,
// all ones or all zeros per cell, and a choice between two values is `select`
// or `keep`: bit operations, which round nothing. A SOLID or held cell is
// computed like any other and masked. A reduction a stop reads (whether every
// cell is within a bound) is the OR of the cells' masks, exact in any order.
//
// An expression several block functions share (a stencil's sum, say) is a
// function of the operands and an index, marked CFDCORE_INLINE. The mark is
// not a hint: GCC inlines an unmarked helper after it has decided which
// structs to split into registers, the operands then stay in memory, and the
// block stays scalar.
//
// Each cell's operations are the reference's, in the reference's order, one
// rounding each (-ffp-contract=off): a block changes how many cells an
// instruction carries, never what a cell computes.

#pragma once

#include <bit>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>

// `restrict` as the compiler spells it: the pointer is the only way the
// function reaches what it points to.
#if defined(__GNUC__) || defined(__clang__)
#define CFDCORE_RESTRICT __restrict__
#elif defined(_MSC_VER)
#define CFDCORE_RESTRICT __restrict
#else
#define CFDCORE_RESTRICT
#endif

// A function inlined into its caller whatever the compiler would choose.
#if defined(__GNUC__) || defined(__clang__)
#define CFDCORE_INLINE [[gnu::always_inline]] inline
#elif defined(_MSC_VER)
#define CFDCORE_INLINE __forceinline
#else
#define CFDCORE_INLINE inline
#endif

// A function the CPU core and the device both call (ADR-018 G, prompt 100):
// `__host__ __device__` where nvcc compiles the file, nothing otherwise, so
// that the CPU build reads the same text with the mark removed and the device
// calls the same expression, one cell per thread. Written after
// CFDCORE_INLINE: `CFDCORE_INLINE CFDCORE_SHARED double f(...)`. A helper
// marked so may call only helpers marked so. nvcc refuses a device call of an
// unmarked function as an error where a kernel makes it, and only as a warning
// (#20011-D, #20014-D) where another marked helper does; the warning is a failed
// build under the core's -Werror (CFD_CORE_WERROR=ON, which scripts/build_core.sh
// and CI use), and without it the build passes and the `cuda` tests fail.
#if defined(__CUDACC__)
#define CFDCORE_SHARED __host__ __device__
#else
#define CFDCORE_SHARED
#endif

// The bits of `from` read as a `To` of the same size: std::bit_cast. In nvcc's
// device pass the builtin std::bit_cast is made of, since std::bit_cast is a
// constexpr host function that nvcc refuses to call from device code without
// its experimental --expt-relaxed-constexpr (prompt 100's experiment on 13.3).
// A macro, so that the host's text is std::bit_cast as before: a wrapper
// function, even one always inlined, moved GCC's register allocation in 64 of
// the CPU core's 811 functions (prompt 100's object comparison). No
// arithmetic: the bits pass unchanged.
#if defined(__CUDA_ARCH__)
#define CFDCORE_BIT_CAST(To, from) __builtin_bit_cast(To, from)
#else
#define CFDCORE_BIT_CAST(To, from) std::bit_cast<To>(from)
#endif

namespace cfdcore::lanes {

// The cells of one block. Eight doubles are one 512-bit vector, two 256-bit
// or four 128-bit ones, so a block is a whole number of vectors at every
// width the compiler may be given.
inline constexpr std::size_t width = 8;

// A cell count as a type, a block function's first parameter: the count
// reaches the function as a template argument, so its loop's trip count is a
// constant, and a callable can pass it on.
template <std::size_t N>
struct cells {};

// Walks the cells from `first` up to, not including, `last`: block(cells<width>{}, m)
// for each whole block starting at cell m, then block(cells<1>{}, m) for each
// cell left. Does nothing when `last` is at or below `first`.
template <typename Block>
CFDCORE_INLINE void for_each_block(std::size_t first, std::size_t last, Block&& block) {
    std::size_t m = first;
    for (; m + width <= last; m += width) {
        block(cells<width>{}, m);
    }
    for (; m < last; ++m) {
        block(cells<1>{}, m);
    }
}

// A condition on one cell: every bit set where it holds, none where it does not.
using mask = std::uint64_t;
inline constexpr mask all = ~mask{0};
inline constexpr mask none = mask{0};

// The mask of a condition.
CFDCORE_INLINE CFDCORE_SHARED mask mask_of(bool condition) { return condition ? all : none; }

// `value` where `m` is set and +0.0 where it is not: the reference's
// `x[cells] = 0.0`. No arithmetic: the bits of `value` pass or do not.
CFDCORE_INLINE CFDCORE_SHARED double keep(mask m, double value) {
    return CFDCORE_BIT_CAST(double, CFDCORE_BIT_CAST(mask, value) & m);
}

// `if_set` where `m` is set, `otherwise` where it is not: the reference's
// `np.where`. No arithmetic: a NaN's payload and a zero's sign pass unchanged.
CFDCORE_INLINE CFDCORE_SHARED double select(mask m, double if_set, double otherwise) {
    return CFDCORE_BIT_CAST(double, (CFDCORE_BIT_CAST(mask, if_set) & m) |
                                        (CFDCORE_BIT_CAST(mask, otherwise) & ~m));
}

// The masks of a bool cell field's complement: `out[i]` is set where
// `flags[i]` is false. An empty `flags` sets every `out[i]`.
//
// flags: one bool per cell, or empty for none set
// out:   output, one mask per cell; its length is the cell count
//
// Throws std::invalid_argument for a non-empty `flags` whose length is not
// `out`'s (a shorter one would be read past its end), in every build.
inline void masks_where_not(std::span<const bool> flags, std::span<mask> out) {
    if (flags.empty()) {
        for (mask& m : out) {
            m = all;
        }
        return;
    }
    if (flags.size() != out.size()) {
        throw std::invalid_argument("masks_where_not: the flags and the masks differ in length");
    }
    for (std::size_t i = 0; i < out.size(); ++i) {
        out[i] = mask_of(!flags[i]);
    }
}

}  // namespace cfdcore::lanes
