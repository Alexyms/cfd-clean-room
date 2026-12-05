"""Edit a copy of the checkout so its CPU core can make the Jacobi sweep in float (prompt 106b).

    python docs/reports/probe106/make_sweep_patch.py TREE

The edit is inert unless ``CFD_PROBE106B_FLOAT_SWEEP`` is set when the process
starts: ``transport`` makes the class step's Jacobi sweeps (the transport
solver's ``implicit_step``) in float; ``all`` makes every Jacobi sweep in float,
the binding's free ``implicit_step`` among them, for the check on fixed inputs.

The form, at each cell of a sweep: the iterate, its neighbours, the face
conductances, the diagonal a_P and the right-hand side b are rounded to float;
the neighbour sum (east, west, then north, south), the residual
(b + sum) - a_P x and the update x + r / a_P are formed in float in the
reference's order; the residual and the next iterate are widened to double and
stored double. A cell that is not an unknown keeps the reference's values (a
residual of +0.0, a held cell's iterate unchanged, a SOLID cell at +0.0). The
stopping test reads the stored residual in double against the double stop, the
leftover is the double pairwise sum of the stored residual, and the set-up (the
diagonal, the right-hand side, the stop), the budget and the field outside the
sweep stay double. ``core/`` in the checkout is never changed.
"""

import sys
from pathlib import Path


def replace(path: Path, old: str, new: str) -> None:
    """Replace the one occurrence of ``old`` in ``path``."""
    text = path.read_text(encoding="utf-8")
    assert text.count(old) == 1, (path, old[:60], text.count(old))
    path.write_text(text.replace(old, new), encoding="utf-8", newline="\n")


def main(tree: Path) -> None:
    """Apply the edit to the copy at ``tree``."""
    scalar_hpp = tree / "core" / "include" / "cfdcore" / "scalar.hpp"
    scalar_cpp = tree / "core" / "src" / "scalar.cpp"
    transport_cpp = tree / "core" / "src" / "transport.cpp"

    replace(
        scalar_hpp,
        "namespace cfdcore::scalar {\n",
        "namespace cfdcore::scalar {\n"
        "\n"
        "// Probe 106b (never committed to core/): the class step's Jacobi sweep in\n"
        "// float. `probe106b_float_sweep` is set by the transport solver around its\n"
        "// implicit step; `probe106b_mode` reads CFD_PROBE106B_FLOAT_SWEEP once: 0\n"
        '// off, 1 "transport", 2 "all".\n'
        "extern thread_local bool probe106b_float_sweep;\n"
        "int probe106b_mode();\n",
    )

    replace(
        scalar_cpp,
        "// The residual alone over N cells from element `first`, as `sweep_cells`\n",
        "// Probe 106b: the sweep's arithmetic in float, its inputs rounded at the\n"
        "// cell, its residual and next iterate widened to double.\n"
        "CFDCORE_INLINE float to_f(double v) { return static_cast<float>(v); }\n"
        "\n"
        "template <typename Where, int D>\n"
        "CFDCORE_INLINE float neighbour_sum_f(Where where, const stencil_row<D>& in,\n"
        "                                     std::size_t i) {\n"
        "    float sum = to_f(in.g[i + 1]) * to_f(east_of(where, in, i)) +\n"
        "                to_f(in.g[i]) * to_f(west_of(where, in, i));\n"
        "    for (int d = 1; d < D; ++d) {\n"
        "        sum = sum + to_f(in.g_high[d][i]) * to_f(in.x_high[d][i]);\n"
        "        sum = sum + to_f(in.g_low[d][i]) * to_f(in.x_low[d][i]);\n"
        "    }\n"
        "    return sum;\n"
        "}\n"
        "\n"
        "template <std::size_t N, typename Where, int D>\n"
        "inline lanes::mask sweep_cells_f(lanes::cells<N>, Where where, const stencil_row<D>& in,\n"
        "                                 std::size_t first, double stop,\n"
        "                                 double* CFDCORE_RESTRICT r,\n"
        "                                 double* CFDCORE_RESTRICT next) {\n"
        "    lanes::mask outside = lanes::none;\n"
        "    for (std::size_t k = 0; k < N; ++k) {\n"
        "        const std::size_t i = first + k;\n"
        "        const float xf = to_f(in.x[i]);\n"
        "        const float af = to_f(in.a_p[i]);\n"
        "        const float rf = (to_f(in.b[i]) + neighbour_sum_f(where, in, i)) - af * xf;\n"
        "        const double ri = lanes::keep(in.free[i], static_cast<double>(rf));\n"
        "        r[i] = ri;\n"
        "        outside |= outside_stop(ri, stop);\n"
        "        const double moved = static_cast<double>(xf + rf / af);\n"
        "        next[i] = lanes::select(in.free[i], moved, lanes::keep(in.fluid[i], in.x[i]));\n"
        "    }\n"
        "    return outside;\n"
        "}\n"
        "\n"
        "template <int D>\n"
        "lanes::mask sweep_row_f(const stencil_row<D> row, std::size_t n, double stop, double* r,\n"
        "                        double* next) {\n"
        "    lanes::mask outside = lanes::none;\n"
        "    for_each_stencil_block(row, n,\n"
        "                           [&](auto count, auto where, const stencil_row<D>& in,\n"
        "                               std::size_t first, std::size_t at) {\n"
        "                               outside |= sweep_cells_f(count, where, in, first, stop,\n"
        "                                                        r + at, next + at);\n"
        "                           });\n"
        "    return outside;\n"
        "}\n"
        "\n"
        "// The residual alone over N cells from element `first`, as `sweep_cells`\n",
    )

    replace(
        scalar_cpp,
        "    std::int64_t sweeps = 0;\n    std::uint64_t id = 0;\n    bool converged = false;\n",
        "    std::int64_t sweeps = 0;\n    std::uint64_t id = 0;\n    bool converged = false;\n"
        "    const bool f32_sweep = probe106b_float_sweep || probe106b_mode() == 2;\n",
    )
    replace(
        scalar_cpp,
        "            outside |= sweep_row(row, n0, stop, r + line.cell, next + line.cell);\n",
        "            outside |= f32_sweep\n"
        "                           ? sweep_row_f(row, n0, stop, r + line.cell, next + line.cell)\n"
        "                           : sweep_row(row, n0, stop, r + line.cell, next + line.cell);\n",
    )
    replace(
        scalar_cpp,
        "}  // namespace cfdcore::scalar\n",
        "thread_local bool probe106b_float_sweep = false;\n"
        "\n"
        "int probe106b_mode() {\n"
        "    static const int mode = [] {\n"
        '        const char* v = std::getenv("CFD_PROBE106B_FLOAT_SWEEP");\n'
        "        if (v == nullptr) {\n"
        "            return 0;\n"
        "        }\n"
        "        const std::string s(v);\n"
        '        return s == "all" ? 2 : (s == "transport" ? 1 : 0);\n'
        "    }();\n"
        "    return mode;\n"
        "}\n"
        "\n"
        "}  // namespace cfdcore::scalar\n",
    )
    replace(
        scalar_cpp,
        '#include "cfdcore/scalar.hpp"\n',
        '#include "cfdcore/scalar.hpp"\n\n#include <cstdlib>\n#include <string>\n',
    )

    replace(
        transport_cpp,
        "    if (scalar::implicit_step(in, implicit_, out, result) != scalar::implicit_status::ok) {\n",
        "    scalar::probe106b_float_sweep = scalar::probe106b_mode() >= 1;\n"
        "    const auto probe106b_status = scalar::implicit_step(in, implicit_, out, result);\n"
        "    scalar::probe106b_float_sweep = false;\n"
        "    if (probe106b_status != scalar::implicit_status::ok) {\n",
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
