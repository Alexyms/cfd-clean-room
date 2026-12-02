// The march on the device against the CPU core's (prompt 102): planted rooms
// marched by `cfdcore::march::run<2>` (the CPU core) and
// `cfdcore::cuda::march::run` (the device) from the same state through the
// same intervals and calls, every call's rows and result and then the whole
// resident state (the class fields, the budgets, the arrival maps, the
// recovery's state, the step count, the time and the hold) compared by bits.
//
// The cases are the prompt's: a release with the vents' recirculation, an
// arrival at the step a reading reaches its threshold and at equality, the
// hold taken and released, a breach mid-chunk, a chunk ending at an interval's
// end, a class stopped while others sweep, the refusals, a restored run, every
// graph shape, and the device's own rules (the graph recorded once an interval,
// the memory returned, the programming errors).

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <vector>

#include "cfdcore/cuda/march.hpp"
#include "cfdcore/cuda/run.hpp"
#include "cfdcore/march.hpp"
#include "cfdcore/transport.hpp"
#include "device_tests.hpp"
#include "planted_room.hpp"

namespace {

namespace hm = cfdcore::march;
namespace dm = cfdcore::cuda::march;
using namespace cuda_tests::rooms;
using cuda_tests::bits;
using cuda_tests::bits_differing;

constexpr double nan = std::numeric_limits<double>::quiet_NaN();

// The rows of n steps, held so that their spans stay valid; every value starts
// as `fill`, so that a row a march did not write shows.
struct row_store {
    row_store(std::size_t n, std::size_t c, std::size_t s, double fill)
        : step(n, -7), t(n, fill), budgets(n * c * hm::budget_terms, fill),
          readings(n * c * s, fill), channels(n * c * s, fill), means(n * c, fill),
          sweeps(n * c, -7), converged(n * c, 7) {}

    hm::rows view() {
        return {step, t, budgets, readings, channels, means, sweeps, converged};
    }

    std::vector<std::int64_t> step;
    std::vector<double> t, budgets, readings, channels, means;
    std::vector<std::int64_t> sweeps;
    std::vector<std::uint8_t> converged;
};

// The values of every term of a budget, by its bits (NaN for a term not set).
std::vector<double> terms_of(const host::budget& b) {
    std::vector<double> out{b.initial.value_or(nan), b.inflow, b.outflow, b.source};
    for (const double d : b.deposited) {
        out.push_back(d);
    }
    out.push_back(b.current.value_or(nan));
    out.push_back(b.leftover);
    return out;
}

// What a pair of marches is set up with beside the room.
struct monitor_plan {
    std::vector<double> thresholds{1.0e3, 1.0e3, 1.0e3};
    std::vector<std::size_t> sensors;
    std::vector<double> onsets{0.0};
    bool recovery = false;
    std::optional<double> hold;
    std::vector<double> target{5.0, 1.0e-30, 2.0};
    std::vector<bool> defined{true, false, true};

    hm::monitor_setup setup() const {
        hm::monitor_setup m;
        m.channels = {{0, 1, 2}, {1, 2}, {2}};
        m.thresholds = thresholds;
        m.sensors = sensors;
        m.onsets = onsets;
        if (recovery) {
            m.recovery = cfdcore::recovery::keys{thresholds, target, defined, hold};
        }
        return m;
    }
};

// Live cells spread over the room, for the sensors.
std::vector<std::size_t> live_cells(const room& r, std::size_t count) {
    std::vector<std::size_t> out;
    for (std::size_t i = r.nx * r.ny / 3; out.size() < count; i += 97) {
        const std::size_t cell = i % (r.nx * r.ny);
        if (!r.solid(cell)) {
            out.push_back(cell);
        }
    }
    return out;
}

// The smallest stable step of the room's classes in its interval.
double smallest_stable(const room& r, const host::interval_input<2>& in) {
    host::solver<2> cpu(*r.scheme, r.spacing(), r.keys(), r.physics());
    EXPECT_TRUE(cpu.set_interval(r.conditions(), in).ok());
    double stable = std::numeric_limits<double>::infinity();
    for (std::size_t k = 0; k < classes; ++k) {
        stable = std::min(stable, cpu.stable_dt(k));
    }
    return stable;
}

// A plan of `steps` steps of dt from t_start whose end is one unit in the last
// place past t_start + steps dt, so that the last step's time is the end's and
// not the product's.
hm::plan plan_of(double t_start, std::int64_t steps, double dt, std::int64_t first = 0) {
    const double end = t_start + static_cast<double>(steps) * dt;
    return {t_start, std::nextafter(end, 1.0e300), dt, steps, first};
}

// The CPU core's march and the device's on one room and monitor, set up and
// stepped alike, every call compared.
struct marches {
    marches(const room& r_, const monitor_plan& m_, std::size_t chunk) : r(r_), m(m_) {
        cpu = std::make_unique<hm::run<2>>(*r.scheme, r.spacing(), r.keys(), r.physics(),
                                           m.setup());
        cfdcore::cuda::status st;
        dev = dm::run::create(*r.scheme, r.spacing(), r.keys(), r.physics(), m.setup(), chunk, st);
        EXPECT_TRUE(st.ok()) << st.call << ": " << st.message;
    }

    std::size_t cells() const { return r.nx * r.ny; }

    // Both restored from the same state: the fields, the budgets, the step and
    // time, the maps and the recovery all as given or not yet set.
    void restore(const std::vector<double>& fields, std::int64_t step = 0, double t = 0.0) {
        hm::resident state;
        state.fields = fields;
        state.budgets.assign(classes, host::budget{});
        state.step = step;
        state.t = t;
        const std::vector<double> maps(m.onsets.size() * classes * cells(), nan);
        state.first_above = maps;
        state.arrival_t = nan;
        const std::vector<double> local(classes * cells(), nan);
        const std::vector<double> sensor(classes * m.sensors.size(), nan);
        const std::vector<double> per_class(classes, nan);
        if (m.recovery) {
            state.last_above = local;
            state.sensor_time = sensor;
            state.mean_time = per_class;
            state.class_since = per_class;
            state.room_since = nan;
            state.recovery_t = nan;
        }
        restore(state);
    }

    void restore(const hm::resident& state) {
        cpu->restore(state);
        ASSERT_TRUE(dev->restore(state).ok());
        expect_state("restore");
    }

    host::refusal interval(const host::interval_input<2>& in, const hm::plan& p) {
        const auto each = r.conditions();
        const host::refusal a = cpu->interval(each, in, p);
        host::refusal b;
        EXPECT_TRUE(dev->interval(each, in, p, b).ok());
        EXPECT_EQ(a.code, b.code);
        EXPECT_EQ(a.size_class, b.size_class);
        EXPECT_EQ(bits(a.value), bits(b.value));
        EXPECT_EQ(cpu->remaining(), dev->remaining());
        return a;
    }

    // n steps on both: the results and the rows written, and the state after.
    hm::result march(std::size_t n) {
        const std::size_t rows_n = std::max<std::size_t>(1, std::min(n, cpu->remaining()));
        const std::size_t s = m.sensors.size();
        row_store a(rows_n, classes, s, -1.5), b(rows_n, classes, s, -1.5);
        const hm::result x = cpu->march(n, a.view());
        hm::result y;
        const cfdcore::cuda::status st = dev->march(n, b.view(), y);
        EXPECT_TRUE(st.ok()) << st.call << ": " << st.message;
        EXPECT_EQ(x.steps, y.steps);
        EXPECT_EQ(x.reason, y.reason);
        EXPECT_EQ(x.refusal.code, y.refusal.code);
        EXPECT_EQ(x.refusal.size_class, y.refusal.size_class);
        EXPECT_EQ(bits(x.refusal.value), bits(y.refusal.value));
        EXPECT_EQ(bits(x.refusal.other), bits(y.refusal.other));
        EXPECT_EQ(x.record.sweeps, y.record.sweeps);
        EXPECT_EQ(x.record.converged, y.record.converged);
        EXPECT_EQ(bits(x.record.leftover), bits(y.record.leftover));
        EXPECT_EQ(bits(x.record.bound), bits(y.record.bound));
        EXPECT_EQ(bits(x.record.accumulated), bits(y.record.accumulated));
        EXPECT_EQ(bits(x.record.supplied), bits(y.record.supplied));
        EXPECT_EQ(x.record.leftover_sums, y.record.leftover_sums);
        // Every row, written or not: a row the CPU core leaves is left alike.
        EXPECT_EQ(a.step, b.step);
        EXPECT_EQ(bits_differing(a.t, b.t), 0u) << "the times";
        EXPECT_EQ(bits_differing(a.budgets, b.budgets), 0u) << "the budgets";
        EXPECT_EQ(bits_differing(a.readings, b.readings), 0u) << "the readings";
        EXPECT_EQ(bits_differing(a.channels, b.channels), 0u) << "the channels";
        if (m.recovery) {
            EXPECT_EQ(bits_differing(a.means, b.means), 0u) << "the means";
        }
        // Rows past those written are left: the CPU core writes the counts of a
        // step a breach or a refusal stops, the device does not.
        const std::size_t written = x.steps * classes;
        EXPECT_TRUE(std::equal(a.sweeps.begin(), a.sweeps.begin() + written, b.sweeps.begin()))
            << "the sweeps";
        EXPECT_TRUE(
            std::equal(a.converged.begin(), a.converged.begin() + written, b.converged.begin()))
            << "the cap flags";
        last_sweeps.assign(a.sweeps.begin(), a.sweeps.begin() + written);
        last_rows = std::move(a);
        expect_state("march");
        return x;
    }

    // The whole resident state, by its bits.
    void expect_state(const char* after) {
        std::vector<double> device_fields(classes * cells());
        EXPECT_TRUE(dev->fields(device_fields).ok());
        const auto host_fields = cpu->fields();
        EXPECT_EQ(bits_differing(std::vector<double>(host_fields.begin(), host_fields.end()),
                                 device_fields),
                  0u)
            << "the fields after " << after;
        for (std::size_t k = 0; k < classes; ++k) {
            host::budget b;
            EXPECT_TRUE(dev->budget_of(k, b).ok());
            EXPECT_EQ(bits_differing(terms_of(cpu->budget_of(k)), terms_of(b)), 0u)
                << "class " << k << "'s budget after " << after;
        }
        std::vector<double> maps;
        double maps_t = 0.0;
        EXPECT_TRUE(dev->maps(maps, maps_t).ok());
        const auto host_maps = cpu->maps().first_above();
        EXPECT_EQ(bits_differing(std::vector<double>(host_maps.begin(), host_maps.end()), maps),
                  0u)
            << "the maps after " << after;
        EXPECT_EQ(bits(cpu->maps().time()), bits(maps_t)) << "the maps' time after " << after;
        if (m.recovery) {
            dm::recovery_state rec;
            EXPECT_TRUE(dev->recovery(rec).ok());
            const auto* tracker = cpu->tracker();
            const auto v = [](std::span<const double> s) {
                return std::vector<double>(s.begin(), s.end());
            };
            EXPECT_EQ(bits_differing(v(tracker->last_above()), rec.last_above), 0u) << after;
            EXPECT_EQ(bits_differing(v(tracker->sensor_time()), rec.sensor_time), 0u) << after;
            EXPECT_EQ(bits_differing(v(tracker->mean_time()), rec.mean_time), 0u) << after;
            EXPECT_EQ(bits_differing(v(tracker->class_since()), rec.class_since), 0u) << after;
            EXPECT_EQ(bits(tracker->room_since()), bits(rec.room_since)) << after;
            EXPECT_EQ(bits(tracker->time()), bits(rec.t)) << after;
        }
        EXPECT_EQ(cpu->step(), dev->step()) << after;
        EXPECT_EQ(bits(cpu->time()), bits(dev->time())) << after;
        EXPECT_EQ(cpu->held(), dev->held()) << after;
        EXPECT_EQ(cpu->remaining(), dev->remaining()) << after;
    }

    const room& r;
    monitor_plan m;
    std::unique_ptr<hm::run<2>> cpu;
    std::unique_ptr<dm::run> dev;
    std::vector<std::int64_t> last_sweeps;
    std::optional<row_store> last_rows;
};

// The room's input without its sources (a release that has ended).
host::interval_input<2> without_sources(const room& r) {
    host::interval_input<2> in = r.input();
    in.sources.clear();
    return in;
}

// A field of zeros (a release from a clean room).
std::vector<double> clean(const room& r) { return std::vector<double>(classes * r.nx * r.ny, 0.0); }

// Every class's planted field, one after another.
std::vector<double> planted(const room& r, const char* kinds[classes]) {
    std::vector<double> out;
    for (std::size_t k = 0; k < classes; ++k) {
        const auto f = r.field(70 + k, kinds[k]);
        out.insert(out.end(), f.begin(), f.end());
    }
    return out;
}

// A chain of marches through a release and after it; with a recovery, a
// clean-out's state is carried too.
TEST(DeviceMarch, AReleaseWithTheVentsRecirculationMarchesAsTheCpuCores) {
    REQUIRE_DEVICE();
    const room r(options{});
    monitor_plan m;
    m.sensors = live_cells(r, 4);
    m.thresholds = {2.0e2, 5.0e1, 1.0e1};
    m.onsets = {0.0, 1.0e-3};
    marches p(r, m, 3);
    p.restore(clean(r));
    const double dt = 0.9 * smallest_stable(r, r.input());
    EXPECT_TRUE(p.interval(r.input(), plan_of(0.0, 9, dt)).ok());
    // Chunks of 4 through a device chunk of 3: launches of 3 and 1, and the last
    // call ending at the interval's end.
    EXPECT_EQ(p.march(4).reason, hm::stop::count);
    EXPECT_EQ(p.march(4).reason, hm::stop::count);
    const hm::result end = p.march(4);
    EXPECT_EQ(end.reason, hm::stop::interval_end);
    EXPECT_EQ(end.steps, 1u);
    // The second interval: the release over, the fields carried.
    const host::interval_input<2> after = without_sources(r);
    const double t0 = p.cpu->time();
    EXPECT_TRUE(p.interval(after, plan_of(t0, 11, 0.9 * smallest_stable(r, after))).ok());
    EXPECT_EQ(p.march(100).reason, hm::stop::interval_end);
    // The premise of "a class stopped while others sweep": some step's classes
    // took different sweeps, so that a class's loop ended while another's ran.
    bool differ = false;
    for (std::size_t row = 0; row + 1 <= p.last_sweeps.size() / classes; ++row) {
        const std::int64_t* s = p.last_sweeps.data() + row * classes;
        differ = differ || s[0] != s[1] || s[1] != s[2];
    }
    EXPECT_TRUE(differ) << "every step's classes took the same sweeps";
    // The arrival maps were written (a cell of a channel above its threshold).
    std::vector<double> maps;
    double t = 0.0;
    ASSERT_TRUE(p.dev->maps(maps, t).ok());
    EXPECT_TRUE(std::any_of(maps.begin(), maps.end(), [](double x) { return !std::isnan(x); }));
}

// Each class's record of each step (its sweeps, cap flag, leftover, bound,
// accumulated leftover, supply and leftovers formed) is the CPU core's class
// step's, the CPU core's solver stepping the same fields beside the march. The
// steps' classes stop at different sweeps, so a class whose solve has stopped
// waits while others sweep: an iteration of it then would form its leftover
// again, which only the count of leftovers formed shows.
TEST(DeviceMarch, EachClassesRecordOfAStepIsTheCpuCoresClassSteps) {
    REQUIRE_DEVICE();
    const room r(options{});
    monitor_plan m;
    m.sensors = live_cells(r, 2);
    marches p(r, m, 4);
    const char* kinds[classes] = {"mixed", "mixed", "mixed"};
    std::vector<double> fields = planted(r, kinds);
    p.restore(fields);
    const double dt = 0.9 * smallest_stable(r, r.input());
    p.interval(r.input(), plan_of(0.0, 8, dt));
    host::solver<2> cpu(*r.scheme, r.spacing(), r.keys(), r.physics());
    ASSERT_TRUE(cpu.set_interval(r.conditions(), r.input()).ok());
    ASSERT_TRUE(cpu.set_step(dt).ok());
    const std::size_t n = r.nx * r.ny;
    bool waited = false;
    for (int step = 0; step < 8; ++step) {
        p.march(1);
        std::vector<host::step_record> device;
        ASSERT_TRUE(p.dev->last_records(device).ok());
        ASSERT_EQ(device.size(), classes);
        std::int64_t most = 0;
        for (std::size_t k = 0; k < classes; ++k) {
            const std::span<double> field(fields.data() + k * n, n);
            host::step_record expected;
            ASSERT_TRUE(cpu.step(k, field, field, expected).ok());
            const host::step_record& got = device[k];
            EXPECT_EQ(got.sweeps, expected.sweeps) << "step " << step << " class " << k;
            EXPECT_EQ(got.converged, expected.converged) << "step " << step << " class " << k;
            EXPECT_EQ(bits(got.leftover), bits(expected.leftover)) << "step " << step;
            EXPECT_EQ(bits(got.bound), bits(expected.bound)) << "step " << step;
            EXPECT_EQ(bits(got.accumulated), bits(expected.accumulated)) << "step " << step;
            EXPECT_EQ(bits(got.supplied), bits(expected.supplied)) << "step " << step;
            EXPECT_EQ(got.leftover_sums, expected.leftover_sums)
                << "step " << step << " class " << k;
            most = std::max(most, expected.sweeps);
        }
        for (std::size_t k = 0; k < classes; ++k) {
            waited = waited || device[k].sweeps < most;
        }
    }
    EXPECT_TRUE(waited) << "no class stopped while another swept";
    const auto march_fields = p.cpu->fields();
    EXPECT_EQ(bits_differing(std::vector<double>(march_fields.begin(), march_fields.end()),
                             fields),
              0u);
}

TEST(DeviceMarch, ARoomWithoutVentsOnTheUpwindLaminarPathMarchesAsTheCpuCores) {
    REQUIRE_DEVICE();
    options o;
    o.vents = false;
    o.turbulent = false;
    o.upwind = true;
    const room r(o);
    monitor_plan m;
    m.sensors = live_cells(r, 2);
    marches p(r, m, 16);
    const char* kinds[classes] = {"mixed", "mixed", "subnormal"};
    p.restore(planted(r, kinds));
    EXPECT_TRUE(p.interval(r.input(), plan_of(0.25, 6, 0.8 * smallest_stable(r, r.input()))).ok());
    EXPECT_EQ(p.march(6).reason, hm::stop::interval_end);
}

// The arrival at the step a reading reaches its threshold, the threshold set
// to the reading itself, so that the test is `>=` at equality.
TEST(DeviceMarch, AnArrivalIsSetAtTheStepAReadingReachesItsThresholdAndAtEquality) {
    REQUIRE_DEVICE();
    const room r(options{});
    monitor_plan find;
    find.sensors = live_cells(r, 3);
    find.thresholds = {1.0e300, 1.0e300, 1.0e300};
    marches probe(r, find, 8);
    probe.restore(clean(r));
    const double dt = 0.9 * smallest_stable(r, r.input());
    const hm::plan plan = plan_of(0.0, 12, dt);
    probe.interval(r.input(), plan);
    probe.march(12);
    // The first sensor whose channel 0 rises above zero: its reading at step 8
    // becomes the threshold.
    const row_store& rows = *probe.last_rows;
    const std::size_t s = find.sensors.size();
    std::size_t sensor = s;
    for (std::size_t j = 0; j < s && sensor == s; ++j) {
        if (rows.channels[7 * classes * s + j] > 0.0 && rows.channels[6 * classes * s + j] <
                                                            rows.channels[7 * classes * s + j]) {
            sensor = j;
        }
    }
    ASSERT_LT(sensor, s) << "no sensor's channel rose by step 8";
    monitor_plan m = find;
    m.thresholds[0] = rows.channels[7 * classes * s + sensor];
    marches p(r, m, 5);
    p.restore(clean(r));
    p.interval(r.input(), plan);
    p.march(12);
    // The CPU core's own map: the sensor's cell set at step 8's time exactly (no
    // earlier step reached it, and equality counts).
    const auto maps = p.cpu->maps().first_above();
    EXPECT_EQ(bits(maps[find.sensors[sensor]]), bits(p.last_rows->t[7]));
}

// A channel's value is its members added in the channel's order. In a room at
// rest that neither moves, diffuses, deposits nor supplies, a step leaves the
// fields as they were, so a cell can hold 1, 1e-16 and -1 in classes 0, 1 and
// 2: channel 0 adds them to 0 in that order, and the order decides whether it
// reaches a threshold of 1e-16 (reversed it is 2^-53, which does).
TEST(DeviceMarch, AChannelIsItsMembersAddedInTheChannelsOrder) {
    REQUIRE_DEVICE();
    options o;
    o.at_rest = true;
    o.vents = false;
    o.turbulent = false;
    o.sources = false;
    o.drift = false;
    o.supply = false;
    o.deposits = false;
    o.diffusive = false;
    const room r(o);
    const std::size_t cell = live_cells(r, 1)[0];
    const std::size_t n = r.nx * r.ny;
    std::vector<double> fields(classes * n, 10.0);
    fields[cell] = 1.0;
    fields[n + cell] = 1.0e-16;
    fields[2 * n + cell] = -1.0;
    monitor_plan m;
    m.sensors = {cell};
    m.thresholds = {1.0e-16, 1.0e3, 1.0e3};
    m.recovery = true;
    marches p(r, m, 4);
    p.restore(fields);
    p.interval(r.input(), plan_of(0.0, 3, 0.05));
    p.march(3);
    // The premise, on the CPU core: the step kept the cell's values, and the
    // channel in its order is below the threshold there (its map not set, its
    // reading zero), while the room's other cells reached it.
    ASSERT_EQ(bits(p.cpu->fields()[cell]), bits(1.0));
    ASSERT_EQ(bits(p.cpu->fields()[2 * n + cell]), bits(-1.0));
    const std::size_t other = live_cells(r, 2)[1];
    EXPECT_TRUE(std::isnan(p.cpu->maps().first_above()[cell]));
    EXPECT_FALSE(std::isnan(p.cpu->maps().first_above()[other]));
    EXPECT_TRUE(std::isnan(p.cpu->tracker()->last_above()[cell]));
    EXPECT_EQ(bits(p.last_rows->channels[0]), bits(0.0));
}

// The hold: the room within spec from the first step, held once the hold
// time has passed (taken), or left before it has (released).
TEST(DeviceMarch, TheHoldIsTakenAndReleased) {
    REQUIRE_DEVICE();
    const room r(options{});
    monitor_plan find;
    find.sensors = live_cells(r, 2);
    find.thresholds = {1.0e300, 1.0e300, 1.0e300};
    find.recovery = true;
    marches probe(r, find, 8);
    probe.restore(clean(r));
    const double dt = 0.9 * smallest_stable(r, r.input());
    const hm::plan plan = plan_of(0.0, 14, dt);
    probe.interval(r.input(), plan);
    probe.march(14);
    // Channel 0's threshold: the larger of the sensors' readings at step 6, so
    // that the room is within spec to step 5 and not from step 6 (the readings
    // rise from a clean room).
    const row_store& rows = *probe.last_rows;
    const std::size_t s = find.sensors.size();
    double at6 = 0.0;
    for (std::size_t j = 0; j < s; ++j) {
        at6 = std::max(at6, rows.channels[5 * classes * s + j]);
    }
    ASSERT_GT(at6, 0.0);
    // The first hold is taken at step 4, before the threshold is met. The other
    // two are released, and the second is the one that tells the device's own
    // within-spec test from a `<=`: the room is within spec from step 1, and at
    // step 6 a sensor reads the threshold exactly. With `<` the room leaves spec
    // there, after 4 dt, and the hold of 4.75 dt is not reached; with `<=` it
    // leaves at step 7, after 5 dt at step 6, and the hold is taken at step 6.
    // The long hold is released either way (7.5 dt), so it cannot tell them.
    for (const double hold : {2.5 * dt, 4.75 * dt, 7.5 * dt}) {
        monitor_plan m = find;
        m.thresholds[0] = at6;
        m.hold = hold;
        marches p(r, m, 3);
        p.restore(clean(r));
        p.interval(r.input(), plan);
        const hm::result x = p.march(14);
        if (hold < 3.0 * dt) {
            EXPECT_EQ(x.reason, hm::stop::held) << "the hold not taken";
            EXPECT_EQ(x.steps, 4u);
            // Held at entry: no step.
            const hm::result again = p.march(3);
            EXPECT_EQ(again.reason, hm::stop::held);
            EXPECT_EQ(again.steps, 0u);
        } else {
            EXPECT_EQ(x.reason, hm::stop::interval_end) << "the hold not released";
            EXPECT_TRUE(std::isnan(p.cpu->tracker()->room_since()));
        }
    }
}

// A reading exactly at its threshold is not below it (the local recovery field
// is above there, `>=`), and a reading exactly at its target is within it (the
// 100:1 time is taken there, `<=`). Both tests are the CPU core's helpers
// (march_cells.hpp), which the device calls from its own compilation, so the
// CPU core's tests do not reach the device's. A decaying field makes the step
// that meets the value the one that tells the two tests apart: the threshold is
// a sensor's channel at step 1, which falls after it, so the cell is above only
// at step 1 and only if equality counts; the target is the same sensor's own
// reading at step 1, within only at step 1 if equality counts.
TEST(DeviceMarch, ARecoveryReadingAtItsThresholdOrItsTargetIsTakenAsTheCpuCoreTakesIt) {
    REQUIRE_DEVICE();
    options o;
    o.sources = false;
    const room r(o);
    monitor_plan find;
    find.sensors = live_cells(r, 12);
    find.thresholds = {1.0e300, 1.0e300, 1.0e300};
    find.recovery = true;
    const char* kinds[classes] = {"mixed", "mixed", "mixed"};
    const double dt = 0.9 * smallest_stable(r, r.input());
    constexpr std::size_t steps = 10;
    const hm::plan plan = plan_of(0.0, steps, dt);
    marches probe(r, find, 4);
    probe.restore(planted(r, kinds));
    probe.interval(r.input(), plan);
    probe.march(steps);
    const row_store& rows = *probe.last_rows;
    const std::size_t s = find.sensors.size();
    const auto channel = [&](std::size_t row, std::size_t j) {
        return rows.channels[(row * classes + 0) * s + j];
    };
    // A sensor whose channel 0 falls below its first reading at once and stays
    // below it.
    std::size_t sensor = s;
    for (std::size_t j = 0; j < s && sensor == s; ++j) {
        bool falls = channel(0, j) > 0.0;
        for (std::size_t row = 1; row < steps && falls; ++row) {
            falls = channel(row, j) < channel(0, j);
        }
        if (falls) {
            sensor = j;
        }
    }
    ASSERT_LT(sensor, s) << "no sensor's channel 0 stays below its first reading";
    monitor_plan m = find;
    m.thresholds[0] = channel(0, sensor);
    m.target[0] = rows.readings[(0 * classes + 0) * s + sensor];
    ASSERT_GT(m.target[0], 0.0);
    marches p(r, m, 4);
    p.restore(planted(r, kinds));
    p.interval(r.input(), plan);
    p.march(steps);
    // The premise, on the CPU core: both times are the first step's, which the
    // `>` and `<` of a strict test would not give.
    const double first = p.last_rows->t[0];
    EXPECT_EQ(bits(p.cpu->tracker()->last_above()[find.sensors[sensor]]), bits(first));
    EXPECT_EQ(bits(p.cpu->tracker()->sensor_time()[0 * s + sensor]), bits(first));
}

// A SOLID cell's channel is zero after a step, so a threshold of zero is met
// there: only the live mask keeps the arrival maps and the recovery's local
// field from setting a SOLID cell, and no other threshold of these tests is low
// enough to show it.
TEST(DeviceMarch, ASolidCellIsNeverReachedOrAboveWhateverTheThreshold) {
    REQUIRE_DEVICE();
    const room r(options{});
    monitor_plan m;
    m.sensors = live_cells(r, 2);
    m.thresholds = {0.0, 1.0e3, 1.0e3};
    m.recovery = true;
    marches p(r, m, 3);
    p.restore(clean(r));
    p.interval(r.input(), plan_of(0.0, 4, 0.9 * smallest_stable(r, r.input())));
    p.march(4);
    std::vector<double> maps;
    double t = 0.0;
    ASSERT_TRUE(p.dev->maps(maps, t).ok());
    dm::recovery_state recovery;
    ASSERT_TRUE(p.dev->recovery(recovery).ok());
    std::size_t solid = 0, reached = 0;
    for (std::size_t cell = 0; cell < p.cells(); ++cell) {
        if (r.solid(cell)) {
            ++solid;
            EXPECT_TRUE(std::isnan(maps[cell])) << "channel 0's map in SOLID cell " << cell;
            EXPECT_TRUE(std::isnan(recovery.last_above[cell])) << "SOLID cell " << cell;
        } else if (!std::isnan(maps[cell])) {
            ++reached;
        }
    }
    EXPECT_GT(solid, 0u);
    EXPECT_GT(reached, 0u) << "a threshold of zero is met by no live cell";
}

// The step and class of a breach, chosen from the CPU core's own budgets: with
// a share of the bound too small to accept any leftover and two sweeps, each
// step's leftover does not depend on the limit, so a limit between two steps'
// ratios breaches at the later one, in the class chosen.
struct breach_at {
    double limit = 0.0;
    std::size_t step = 0;
    std::size_t size_class = 0;
};

std::optional<breach_at> choose_breach(const row_store& rows, std::size_t steps) {
    const auto ratio = [&](std::size_t row, std::size_t k) {
        const double* b = rows.budgets.data() + (row * classes + k) * hm::budget_terms;
        const double supplied = b[0] + b[1] + b[3];
        return b[9] == 0.0 ? 0.0 : std::fabs(b[9]) / supplied;
    };
    double before = 0.0;
    for (std::size_t row = 0; row < steps; ++row) {
        for (std::size_t k = 0; k < classes; ++k) {
            const double x = ratio(row, k);
            if (row >= 2 && k + 1 < classes && x > before && x > 0.0) {
                // The largest limit at or below the ratio that the breach test
                // meets on the CPU core's own operands.
                const double* b = rows.budgets.data() + (row * classes + k) * hm::budget_terms;
                const double supplied = b[0] + b[1] + b[3];
                double limit = x;
                while (!(std::fabs(b[9]) >= limit * supplied)) {
                    limit = std::nextafter(limit, 0.0);
                }
                if (limit > before) {
                    return breach_at{limit, row, k};
                }
            }
            before = std::max(before, x);
        }
    }
    return std::nullopt;
}

TEST(DeviceMarch, ABreachMidChunkStopsTheMarchInItsStepAndClass) {
    REQUIRE_DEVICE();
    options o;
    o.share = 1.0e-300;
    o.max_sweeps = 2;
    o.limit = 0.5;
    o.sources = false;
    const room probe_room(o);
    monitor_plan m;
    m.sensors = live_cells(probe_room, 2);
    marches probe(probe_room, m, 8);
    // Class 1's leftover the largest share of its supply: classes 0 and 2 start
    // from subnormal fields, their leftovers small and not zero, so that class 1
    // breaches first and class 2, which the device steps beside it, is put back.
    const char* kinds[classes] = {"subnormal", "mixed", "subnormal"};
    probe.restore(planted(probe_room, kinds));
    const double dt = 0.9 * smallest_stable(probe_room, probe_room.input());
    const hm::plan plan = plan_of(0.0, 10, dt);
    probe.interval(probe_room.input(), plan);
    ASSERT_EQ(probe.march(10).reason, hm::stop::interval_end);
    const auto chosen = choose_breach(*probe.last_rows, 10);
    ASSERT_TRUE(chosen.has_value()) << "no step and class to breach";
    o.limit = chosen->limit;
    const room r(o);
    marches p(r, m, 4);
    p.restore(planted(r, kinds));
    p.interval(r.input(), plan);
    const hm::result x = p.march(10);
    EXPECT_EQ(x.reason, hm::stop::breach);
    EXPECT_EQ(x.steps, chosen->step);
    EXPECT_EQ(static_cast<std::size_t>(x.refusal.size_class), chosen->size_class);
}

// The refusals: a field not finite (before the step), a step above a class's
// stable step, a bound that is negative (after the booking, the classes after
// it having taken the step on the device and put back: in class 1 of the three
// one class follows it, in class 0 two do).
TEST(DeviceMarch, ARefusalStopsTheMarchInItsStepAndClass) {
    REQUIRE_DEVICE();
    const room r(options{});
    monitor_plan m;
    m.sensors = live_cells(r, 2);
    const double dt = 0.9 * smallest_stable(r, r.input());
    {
        marches p(r, m, 4);
        const char* kinds[classes] = {"mixed", "mixed", "mixed"};
        std::vector<double> fields = planted(r, kinds);
        fields[r.nx * r.ny + live_cells(r, 1)[0]] = nan;
        p.restore(fields);
        p.interval(r.input(), plan_of(0.0, 5, dt));
        const hm::result x = p.march(5);
        EXPECT_EQ(x.reason, hm::stop::refused);
        EXPECT_EQ(x.refusal.code, host::status::field_not_finite);
        EXPECT_EQ(x.refusal.size_class, 1);
    }
    {
        marches p(r, m, 4);
        const char* kinds[classes] = {"mixed", "negative", "mixed"};
        p.restore(planted(r, kinds));
        p.interval(r.input(), plan_of(0.0, 5, dt));
        const hm::result x = p.march(5);
        EXPECT_EQ(x.reason, hm::stop::refused);
        EXPECT_EQ(x.refusal.code, host::status::bound_negative_or_nan);
        EXPECT_EQ(x.refusal.size_class, 1);
    }
    {
        // The refusing class first: both classes after it have taken the step on
        // the device, and both are put back, not only the one beside it.
        marches p(r, m, 4);
        const char* kinds[classes] = {"negative", "mixed", "mixed"};
        const std::vector<double> start = planted(r, kinds);
        p.restore(start);
        p.interval(r.input(), plan_of(0.0, 5, dt));
        const hm::result x = p.march(5);
        EXPECT_EQ(x.reason, hm::stop::refused);
        EXPECT_EQ(x.refusal.code, host::status::bound_negative_or_nan);
        EXPECT_EQ(x.refusal.size_class, 0);
        // The premise, on the CPU core: its classes after the refusing one were
        // never stepped, so the device's put-back must give their fields back.
        const std::size_t n = r.nx * r.ny;
        const auto after = p.cpu->fields();
        EXPECT_EQ(bits_differing(std::vector<double>(after.begin() + n, after.end()),
                                 std::vector<double>(start.begin() + n, start.end())),
                  0u);
    }
    {
        // A step between the classes' stable steps: the first class above it
        // refuses.
        host::solver<2> cpu(*r.scheme, r.spacing(), r.keys(), r.physics());
        ASSERT_TRUE(cpu.set_interval(r.conditions(), r.input()).ok());
        std::vector<double> stable;
        for (std::size_t k = 0; k < classes; ++k) {
            stable.push_back(cpu.stable_dt(k));
        }
        const auto [low, high] = std::minmax_element(stable.begin(), stable.end());
        ASSERT_LT(*low, *high);
        marches p(r, m, 4);
        p.restore(clean(r));
        p.interval(r.input(), plan_of(0.0, 5, 0.5 * (*low + *high)));
        const hm::result x = p.march(5);
        EXPECT_EQ(x.reason, hm::stop::refused);
        EXPECT_EQ(x.refusal.code, host::status::dt_above_stable);
    }
}

// A run restored on the device from the CPU core's state mid-interval goes on
// as the CPU core's uninterrupted run.
TEST(DeviceMarch, ARunRestoredMidIntervalGoesOnAsTheUninterruptedOne) {
    REQUIRE_DEVICE();
    const room r(options{});
    monitor_plan m;
    m.sensors = live_cells(r, 3);
    m.recovery = true;
    m.thresholds = {3.0e1, 2.0e1, 1.0e1};
    const double dt = 0.9 * smallest_stable(r, r.input());
    const hm::plan plan = plan_of(0.0, 12, dt);
    marches whole(r, m, 8);
    whole.restore(clean(r));
    whole.interval(r.input(), plan);
    whole.march(5);
    // The CPU core's state at step 5, handed to a fresh pair.
    const auto* tracker = whole.cpu->tracker();
    const auto fields = whole.cpu->fields();
    std::vector<double> f(fields.begin(), fields.end());
    hm::resident state;
    state.fields = f;
    for (std::size_t k = 0; k < classes; ++k) {
        state.budgets.push_back(whole.cpu->budget_of(k));
    }
    state.step = whole.cpu->step();
    state.t = whole.cpu->time();
    state.first_above = whole.cpu->maps().first_above();
    state.arrival_t = whole.cpu->maps().time();
    state.last_above = tracker->last_above();
    state.sensor_time = tracker->sensor_time();
    state.mean_time = tracker->mean_time();
    state.class_since = tracker->class_since();
    state.room_since = tracker->room_since();
    state.recovery_t = tracker->time();
    marches resumed(r, m, 8);
    resumed.restore(state);
    whole.march(7);
    resumed.interval(r.input(), hm::plan{plan.t_start, plan.t_end, plan.dt, plan.steps, 5});
    resumed.march(7);
    std::vector<double> a(classes * r.nx * r.ny), b(classes * r.nx * r.ny);
    ASSERT_TRUE(whole.dev->fields(a).ok());
    ASSERT_TRUE(resumed.dev->fields(b).ok());
    EXPECT_EQ(bits_differing(a, b), 0u);
    EXPECT_EQ(bits(whole.dev->time()), bits(resumed.dev->time()));
}

// Every shape of the march's graph gives the same bits.
TEST(DeviceMarch, EveryGraphShapeGivesTheSameBits) {
    REQUIRE_DEVICE();
    const room r(options{});
    monitor_plan m;
    m.sensors = live_cells(r, 2);
    m.recovery = true;
    const double dt = 0.9 * smallest_stable(r, r.input());
    for (const bool outer : {true, false}) {
        marches p(r, m, 3);
        p.dev->set_shape(dm::shape{outer});
        p.restore(clean(r));
        p.interval(r.input(), plan_of(0.0, 7, dt));
        p.march(5);
        p.march(5);
    }
}

// The graph is recorded at an interval's first march and replayed after it,
// and its nodes are the classes-together step's.
TEST(DeviceMarch, TheGraphIsRecordedOnceAnInterval) {
    REQUIRE_DEVICE();
    const room r(options{});
    monitor_plan m;
    m.sensors = live_cells(r, 2);
    marches p(r, m, 2);
    p.restore(clean(r));
    const double dt = 0.9 * smallest_stable(r, r.input());
    p.interval(r.input(), plan_of(0.0, 9, dt));
    p.march(3);
    p.march(3);
    EXPECT_EQ(p.dev->recordings(), 1);
    p.interval(r.input(), plan_of(p.cpu->time(), 4, dt));
    p.march(4);
    EXPECT_EQ(p.dev->recordings(), 2) << "recorded again once an interval clears the slot";
    // The step outside the solves' loop in the default form: the copy, three
    // batches of a terms kernel, the leaves and their reader, the fluxes, the
    // update, the set-up, the loop, the final leftovers, the outputs, the close
    // and the cells' observation.
    EXPECT_EQ(p.dev->nodes().per_step, 18);
    EXPECT_EQ(p.dev->nodes().per_iteration, 1);
}

TEST(DeviceMarch, TheDevicesMemoryIsReturnedWhenTheRunEnds) {
    REQUIRE_DEVICE();
    const room r(options{});
    monitor_plan m;
    m.sensors = live_cells(r, 2);
    m.recovery = true;
    std::size_t before = 0, total = 0, after = 0;
    ASSERT_TRUE(cfdcore::cuda::device_memory(before, total).ok());
    {
        marches p(r, m, 64);
        p.restore(clean(r));
        p.interval(r.input(), plan_of(0.0, 3, 0.9 * smallest_stable(r, r.input())));
        p.march(3);
    }
    ASSERT_TRUE(cfdcore::cuda::device_memory(after, total).ok());
    EXPECT_EQ(before, after);
}

// The CPU core's programming errors, refused alike with its messages.
TEST(DeviceMarch, ProgrammingErrorsAreRefusedAsTheCpuCoreRefusesThem) {
    REQUIRE_DEVICE();
    const room r(options{});
    monitor_plan m;
    m.sensors = live_cells(r, 2);
    const auto message = [](const auto& call) -> std::string {
        try {
            call();
        } catch (const std::invalid_argument& e) {
            return e.what();
        }
        return "no refusal";
    };
    marches p(r, m, 4);
    row_store rows(4, classes, m.sensors.size(), 0.0);
    hm::result y;
    EXPECT_EQ(message([&] { p.cpu->interval(r.conditions(), r.input(), plan_of(0.0, 3, 1e-3)); }),
              message([&] {
                  host::refusal f;
                  (void)p.dev->interval(r.conditions(), r.input(), plan_of(0.0, 3, 1e-3), f);
              }));
    p.restore(clean(r));
    EXPECT_EQ(message([&] { p.cpu->march(2, rows.view()); }),
              message([&] { (void)p.dev->march(2, rows.view(), y); }));
    const hm::plan bad{0.0, 1.0, 0.1, 3, 3};
    EXPECT_EQ(message([&] { p.cpu->interval(r.conditions(), r.input(), bad); }), message([&] {
                  host::refusal f;
                  (void)p.dev->interval(r.conditions(), r.input(), bad, f);
              }));
    p.interval(r.input(), plan_of(0.0, 9, 0.9 * smallest_stable(r, r.input())));
    row_store short_rows(1, classes, m.sensors.size(), 0.0);
    EXPECT_EQ(message([&] { p.cpu->march(5, short_rows.view()); }),
              message([&] { (void)p.dev->march(5, short_rows.view(), y); }));
    hm::resident wrong;
    wrong.fields = std::vector<double>(3, 0.0);
    EXPECT_EQ(message([&] { p.cpu->restore(wrong); }),
              message([&] { (void)p.dev->restore(wrong); }));
    monitor_plan outside = m;
    outside.sensors = {r.nx * r.ny};
    cfdcore::cuda::status st;
    EXPECT_EQ(message([&] {
                  hm::run<2>(*r.scheme, r.spacing(), r.keys(), r.physics(), outside.setup());
              }),
              message([&] {
                  (void)dm::run::create(*r.scheme, r.spacing(), r.keys(), r.physics(),
                                        outside.setup(), 4, st);
              }));
    EXPECT_THROW((void)dm::run::create(*r.scheme, r.spacing(), r.keys(), r.physics(), m.setup(),
                                       0, st),
                 std::invalid_argument);
}

}  // namespace
