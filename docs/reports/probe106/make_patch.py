"""Edit a copy of the checkout so its CPU core can form the class step's flux in float.

    python make_patch.py TREE

The edit is inert unless CFD_PROBE106_FLOAT_FLUX is set when the process starts:
"transport" forms the class step's advective flux (the transport solver's call)
in float; "all" forms every advective_flux call in float (the binding's free
function among them, for the check on captured faces). Each face's inputs are
rounded to float at the block's boundary, the flux and the limiter are formed
in float, and the face flux is widened back to double. Every sum, residual,
stop and the budget stay double.

Round 0's script as it ran from results/builder106/ (float_tree.sh called
it), committed in round 1 (review S6).
"""

import sys
from pathlib import Path

tree = Path(sys.argv[1])


def replace(path: Path, old: str, new: str) -> None:
    text = path.read_text(encoding="utf-8")
    assert text.count(old) == 1, (path, old[:60], text.count(old))
    path.write_text(text.replace(old, new), encoding="utf-8", newline="\n")


scalar_hpp = tree / "core" / "include" / "cfdcore" / "scalar.hpp"
scalar_cpp = tree / "core" / "src" / "scalar.cpp"
transport_cpp = tree / "core" / "src" / "transport.cpp"

# 1. The switch, declared where both callers see it.
replace(
    scalar_hpp,
    "namespace cfdcore::scalar {\n",
    "namespace cfdcore::scalar {\n"
    "\n"
    "// Probe 106 (never committed to core/): the class step's flux in float.\n"
    "// `probe106_float_flux` is set by the transport solver around its call;\n"
    '// `probe106_mode` reads CFD_PROBE106_FLOAT_FLUX once: 0 off, 1 "transport",\n'
    '// 2 "all".\n'
    "extern thread_local bool probe106_float_flux;\n"
    "int probe106_mode();\n",
)

# 2. The float forms of the face's arithmetic, and the switch read per call.
replace(
    scalar_cpp,
    "// Which ends of its lines a run of interior faces is at.\nenum class line_end { none, low, high, both };\n",
    """// Probe 106: the face's arithmetic in float, inputs and output double.
bool g_f32 = false;

inline float np_minimum_f(float a, float b) { return (a < b || a != a) ? a : b; }
inline float np_maximum_f(float a, float b) { return (a > b || a != a) ? a : b; }

inline float limited_face_value_f(float c_up, float c_c, float c_d, float quick) {
    const float d_down = c_d - c_c;
    const bool defined = d_down != 0.0f;
    const float r = (c_c - c_up) / d_down;
    const float psi_quick = 2.0f * (quick - c_c) / d_down;
    float low = np_minimum_f(2.0f * r, (1.0f + 3.0f * r) / 4.0f);
    low = np_minimum_f(low, psi_quick);
    low = np_minimum_f(low, 2.0f);
    const float psi = np_maximum_f(0.0f, low);
    return defined ? c_c + 0.5f * psi * d_down : c_c;
}

inline double quick_face_flux_f(double f64, double low64, double high64, double below64,
                                double above64, lanes::mask solid_below,
                                lanes::mask solid_above, double wp0, double wp1, double wp2,
                                double wn0, double wn1, double wn2) {
    const float f = static_cast<float>(f64);
    const float low = static_cast<float>(low64);
    const float high = static_cast<float>(high64);
    const float below = static_cast<float>(below64);
    const float above = static_cast<float>(above64);
    const bool positive = f > 0.0f;
    const float c_c = positive ? low : high;
    const float c_d = positive ? high : low;
    const float far = positive ? below : above;
    const float unlimited = static_cast<float>(positive ? wp0 : wn0) * far +
                            static_cast<float>(positive ? wp1 : wn1) * c_c +
                            static_cast<float>(positive ? wp2 : wn2) * c_d;
    const bool far_solid = positive ? solid_below != lanes::none : solid_above != lanes::none;
    const float c_up = far_solid ? c_c : far;
    const float quick = far_solid ? c_c : unlimited;
    return static_cast<double>(f * limited_face_value_f(c_up, c_c, c_d, quick));
}

inline double upwind_face_flux_f(double f64, double low, double high) {
    const float f = static_cast<float>(f64);
    return static_cast<double>(f * static_cast<float>(f > 0.0f ? low : high));
}

inline double times_f(double a, double b) {
    return static_cast<double>(static_cast<float>(a) * static_cast<float>(b));
}

// Which ends of its lines a run of interior faces is at.
enum class line_end { none, low, high, both };
""",
)
replace(
    scalar_cpp,
    "        out[i] = flux[i] * node;\n",
    "        out[i] = g_f32 ? times_f(flux[i], node) : flux[i] * node;\n",
)
replace(
    scalar_cpp,
    "        out[i] = upwind_face_flux(in.flux[i], in.low[i], in.high[i]);\n",
    "        out[i] = g_f32 ? upwind_face_flux_f(in.flux[i], in.low[i], in.high[i])\n"
    "                       : upwind_face_flux(in.flux[i], in.low[i], in.high[i]);\n",
)
replace(
    scalar_cpp,
    "        out[i] = quick_face_flux(in.flux[i], low, high, below, above, solid_below, solid_above,\n"
    "                                 in.w_pos[0][w], in.w_pos[1][w], in.w_pos[2][w], in.w_neg[0][w],\n"
    "                                 in.w_neg[1][w], in.w_neg[2][w]);\n",
    "        out[i] = g_f32 ? quick_face_flux_f(in.flux[i], low, high, below, above, solid_below,\n"
    "                                           solid_above, in.w_pos[0][w], in.w_pos[1][w],\n"
    "                                           in.w_pos[2][w], in.w_neg[0][w], in.w_neg[1][w],\n"
    "                                           in.w_neg[2][w])\n"
    "                       : quick_face_flux(in.flux[i], low, high, below, above, solid_below,\n"
    "                                         solid_above, in.w_pos[0][w], in.w_pos[1][w],\n"
    "                                         in.w_pos[2][w], in.w_neg[0][w], in.w_neg[1][w],\n"
    "                                         in.w_neg[2][w]);\n",
)
replace(
    scalar_cpp,
    "    double* face_out = out.data();\n"
    "    // The faces are walked by rows of the field",
    "    double* face_out = out.data();\n"
    "    g_f32 = probe106_float_flux || probe106_mode() == 2;\n"
    "    // The faces are walked by rows of the field",
)
replace(
    scalar_cpp,
    "            out[face] = vent_face_flux(flux[face], g.solid(low), g.solid(high), inflow[face],\n"
    "                                       c[low], c[high]);\n",
    "            if (g_f32) {\n"
    "                const bool entering = (g.solid(low) && flux[face] > 0.0) ||\n"
    "                                      (g.solid(high) && flux[face] < 0.0);\n"
    "                const double room = g.solid(low) ? c[high] : c[low];\n"
    "                out[face] = times_f(flux[face], entering ? inflow[face] : room);\n"
    "                continue;\n"
    "            }\n"
    "            out[face] = vent_face_flux(flux[face], g.solid(low), g.solid(high), inflow[face],\n"
    "                                       c[low], c[high]);\n",
)
replace(
    scalar_cpp,
    "template void advective_flux<1>(",
    "thread_local bool probe106_float_flux = false;\n"
    "\n"
    "int probe106_mode() {\n"
    "    static const int mode = [] {\n"
    '        const char* v = std::getenv("CFD_PROBE106_FLOAT_FLUX");\n'
    "        if (v == nullptr) {\n"
    "            return 0;\n"
    "        }\n"
    "        const std::string s(v);\n"
    '        return s == "all" ? 2 : (s == "transport" ? 1 : 0);\n'
    "    }();\n"
    "    return mode;\n"
    "}\n"
    "\n"
    "template void advective_flux<1>(",
)
replace(
    scalar_cpp,
    '#include "cfdcore/scalar.hpp"\n',
    '#include "cfdcore/scalar.hpp"\n\n#include <cstdlib>\n#include <string>\n',
)

# 3. The transport solver's call in float when the mode asks.
replace(
    transport_cpp,
    "    recirculate(k);\n    for (int d = 0; d < D; ++d) {\n",
    "    recirculate(k);\n"
    "    scalar::probe106_float_flux = scalar::probe106_mode() >= 1;\n"
    "    for (int d = 0; d < D; ++d) {\n",
)
replace(
    transport_cpp,
    "        scalar::advective_flux(*scheme_, d, c_, q.flux[d], q.inflow[d], keys_.upwind, vents,\n"
    "                               adv_[d]);\n"
    "    }\n",
    "        scalar::advective_flux(*scheme_, d, c_, q.flux[d], q.inflow[d], keys_.upwind, vents,\n"
    "                               adv_[d]);\n"
    "    }\n"
    "    scalar::probe106_float_flux = false;\n",
)
print("patched", tree)
