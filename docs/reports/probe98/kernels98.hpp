// Prompt 98, item 3: the device side of the parity probe (kernels98.cu), called
// from its host side (parity98.cpp). The file is built twice: with the core's
// CUDA flags (--fmad=false) and with nvcc's default contraction (--fmad=true),
// the build named by `build_name()`.

#pragma once

#include <cstddef>
#include <span>
#include <vector>

namespace probe98 {

// "fmad_false" or "fmad_true": which flags this object was built with, read
// from the preprocessor definition the probe's CMakeLists.txt sets.
const char* build_name();

// The UMIST-limited QUICK face value (scalar::limited_face_value) on the
// device, elementwise: a transcription of the core's expressions in the core's
// order. All five arrays the same length; `out` overlaps no input.
void limited_face_values(std::span<const double> c_up, std::span<const double> c_c,
                         std::span<const double> c_d, std::span<const double> quick,
                         std::span<double> out);

// CUDA's double precision log, pow and exp, elementwise on the device.
enum class function { log, pow, exp };
void elementary(function f, std::span<const double> x, std::span<const double> y,
                std::span<double> out);

// One reduction's plan: the leaves and inner nodes of NumPy's pairwise tree
// over each block, as cfdcore::reduce forms them, and the blocks' roots in
// block order. Built on the host (plan_of), evaluated on the device.
struct plan {
    std::vector<std::size_t> leaf_first;  // each leaf's first term
    std::vector<std::size_t> leaf_count;  // and its count, 1 to 128
    std::vector<int> node_left;           // each inner node's children, by id: a
    std::vector<int> node_right;          // leaf's id is its index, a node's the
                                          // leaves' count plus its index
    std::vector<int> level_start;         // nodes by height, ascending; level h is
                                          // node_left[level_start[h] .. level_start[h + 1])
    std::vector<int> roots;               // each block's root, in block order
};

// The plan of `n` terms cut into blocks of `block` (the last holding what
// remains), each block's tree NumPy's pairwise tree (reduce.cpp's `pairwise`).
plan plan_of(std::size_t n, std::size_t block);

// The fixed-order reductions on the device, evaluated from a plan: the leaves
// summed by one thread each in pairwise's order (eight accumulators, or one
// below eight terms), the inner nodes level by level, then the blocks' roots
// added to 0.0 in block order by one thread. `b` empty gives a sum of `a`,
// else the dot product of `a` and `b` (each term one rounded product).
double fixed_order(const plan& p, std::span<const double> a, std::span<const double> b);

// The seconds of one call, the median of repeated timed batches on the device:
// the fixed order of a plan; CUB's DeviceReduce::Sum of `a`; and a tree dot
// product by warp shuffles (block partials, then one block over them). Each is
// timed twice: its kernels launched one after another on a stream (`seconds`),
// and the same batch captured once as a CUDA graph and the graph launched
// (`graph_seconds`), which leaves out most of each launch's cost. Each returns
// its own result beside its times.
struct timed {
    double seconds = 0.0;
    double graph_seconds = 0.0;
    double result = 0.0;
};
timed time_fixed_order(const plan& p, std::span<const double> a, std::span<const double> b);
timed time_cub_sum(std::span<const double> a);
timed time_tree_dot(std::span<const double> a, std::span<const double> b);

}  // namespace probe98
