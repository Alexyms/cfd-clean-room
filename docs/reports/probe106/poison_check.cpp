// Round 0's check as poison_check.sh compiled it from results/builder106/,
// committed in round 1 (review S6).
// Does the poisoned library fill a run's arena? Download a carved cell field that
// nothing has written and print its first value's bits.
#include "cfdcore/cuda/run.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

int main() {
    using namespace cfdcore::cuda;
    const cfdcore::layout::layout<2> fields({8, 8});
    status s;
    auto run = device_run<2>::create(fields, device_run<2>::cell_field_bytes(fields), s);
    if (!s.ok()) {
        std::printf("create failed: %s\n", s.message.c_str());
        return 1;
    }
    const device_span cell = run->cell_field();
    std::vector<double> out(fields.cell_count(), 0.0);
    s = run->download(cell, out);
    if (!s.ok()) {
        std::printf("download failed: %s\n", s.message.c_str());
        return 1;
    }
    std::uint64_t bits = 0;
    std::memcpy(&bits, &out[0], sizeof bits);
    std::printf("first value %g bits 0x%016llx\n", out[0], static_cast<unsigned long long>(bits));
    return 0;
}
