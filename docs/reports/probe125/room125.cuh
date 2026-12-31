// The room prompt 125 times, read from room125.txt.

#pragma once

#include "flow125.cuh"

#include <fstream>
#include <sstream>

namespace probe {

struct room {
    geometry g;
    double supply;        // m/s
    double supply_flow;   // m^3/s
    double return_speed;  // m/s
};

// The room of a file at n0 cells along x. levels: the cells of height, or 0 for
// the file's own height; the ceiling is wherever they end.
inline room read_room(const std::string& path, int n0, int levels = 0) {
    std::ifstream file(path);
    if (!file) {
        std::fprintf(stderr, "cannot read %s\n", path.c_str());
        std::exit(2);
    }
    std::array<double, 3> size{};
    double supply = 0.0;
    std::vector<std::array<double, 4>> strips;
    std::vector<std::array<double, 6>> boxes;
    std::string line, word, name;
    while (std::getline(file, line)) {
        std::istringstream in(line);
        if (!(in >> word) || word[0] == '#') continue;
        if (word == "size") in >> size[0] >> size[1] >> size[2];
        if (word == "supply") in >> supply;
        if (word == "return") {
            auto& s = strips.emplace_back();
            for (double& v : s) in >> v;
        }
        if (word == "box") {
            in >> name;
            auto& b = boxes.emplace_back();
            for (double& v : b) in >> v;
        }
    }
    room r;
    geometry& g = r.g;
    g.h = size[0] / n0;
    for (int d = 0; d < 3; ++d) g.n[d] = int(std::lround(size[d] / g.h));
    if (levels > 0) g.n[2] = levels;
    g.solid.assign(g.cells(), 0);
    for (int d = 0; d < 3; ++d) g.boundary[d].assign(g.face_count(d), 0.0);
    const auto inside = [&](double low, double high, int i) {
        const double centre = (i + 0.5) * g.h;
        return centre > low && centre < high;
    };
    g.each([&](int i, int j, int k, int c) {
        for (const auto& b : boxes) {
            if (inside(b[0], b[1], i) && inside(b[2], b[3], j) && inside(b[4], b[5], k)) {
                g.solid[c] = 1;
            }
        }
    });
    int openings = 0;
    std::vector<std::uint8_t> is_return(g.n[0] * g.n[1], 0);
    for (int j = 0; j < g.n[1]; ++j) {
        for (int i = 0; i < g.n[0]; ++i) {
            for (const auto& s : strips) {
                if (inside(s[0], s[1], i) && inside(s[2], s[3], j) && g.fluid(i, j, 0)) {
                    is_return[i + g.n[0] * j] = 1;
                }
            }
            openings += is_return[i + g.n[0] * j];
        }
    }
    r.supply = supply;
    r.supply_flow = supply * g.h * g.h * g.n[0] * g.n[1];
    r.return_speed = supply * g.n[0] * g.n[1] / openings;
    for (int j = 0; j < g.n[1]; ++j) {
        for (int i = 0; i < g.n[0]; ++i) {
            g.boundary[2][g.face(2, i, j, g.n[2])] = -supply;
            if (is_return[i + g.n[0] * j]) g.boundary[2][g.face(2, i, j, 0)] = -r.return_speed;
        }
    }
    return r;
}

}  // namespace probe
