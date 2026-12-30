// The room of prompt 125, section 3 (room125.txt): the mass check and the timings.
//
//   room125 develop   --cells n --courant C --state FILE
//       from rest until the pressure solve's work per step has levelled off
//   room125 tolerance --cells n --state FILE --rtol r --courant C --steps m
//       the pressure work and the mass left over at one tolerance
//   room125 courant   --cells n --state FILE --courant C --steps 2000
//       whether the flow grows at a fixed time step
//   room125 time      --cells n --state FILE --courant C
//       the time of a step, whole and in parts, and of the carried quantity
//   room125 long      --cells n --state FILE --courant C --minutes 20 --slices FILE
//       one long run, its rate through it, and two slices of the flow at its end
//
// All take --precision single|double, --scheme ab2|rk3, --solver cg|mg, --rtol,
// --sweeps, --relaxation, --room FILE and --out FILE. Each writes one record.
//
// The Courant number is dt / h times the largest, over the fluid cells, of
// |u| + |v| + |w|, each the larger of the cell's two face speeds. A run's time
// step is set from the Courant number asked for and the speed the state file
// carries, the mean of that largest sum over the development's last windows, and
// is then fixed.

#include "options125.hpp"
#include "room125.cuh"

#include <fstream>
#include <random>

using namespace probe;

namespace {

constexpr double kinematic_viscosity = 1.81e-5 / 1.2;  // the default room's air, m^2/s
constexpr double smagorinsky_constant = 0.1;
constexpr double start_disturbance = 0.01;  // m/s, either way

// A developed flow on disk: this header, then u, v, w, p as 4-byte floats.
struct state_header {
    int n[3];
    double time;       // simulated, s
    double speed_sum;  // m/s, the mean over the last windows
    double energy;     // m^2/s^2, the same
};

template <class T>
void write_state(const flow<T>& f, const state_header& header, const std::string& path) {
    std::ofstream file(path, std::ios::binary);
    file.write(reinterpret_cast<const char*>(&header), sizeof header);
    for (const array<T>* field : {&f.u[0], &f.u[1], &f.u[2], &f.p}) {
        const std::vector<T> held = field->download();
        const std::vector<float> single(held.begin(), held.end());
        file.write(reinterpret_cast<const char*>(single.data()), sizeof(float) * single.size());
    }
    if (!file) {
        std::fprintf(stderr, "cannot write %s\n", path.c_str());
        std::exit(2);
    }
}

template <class T>
state_header read_state(flow<T>& f, const std::string& path) {
    std::ifstream file(path, std::ios::binary);
    state_header header{};
    file.read(reinterpret_cast<char*>(&header), sizeof header);
    std::array<std::vector<double>, 3> velocity;
    for (int d = 0; d < 3; ++d) {
        std::vector<float> single(f.u[d].size);
        file.read(reinterpret_cast<char*>(single.data()), sizeof(float) * single.size());
        velocity[d].assign(single.begin(), single.end());
        // The given faces are set again in this precision.
        for (std::size_t m = 0; m < single.size(); ++m) {
            if (f.g.boundary[d][m] != 0.0) velocity[d][m] = f.g.boundary[d][m];
        }
    }
    std::vector<float> single(f.cells);
    file.read(reinterpret_cast<char*>(single.data()), sizeof(float) * single.size());
    if (!file || header.n[0] != f.g.n[0]) {
        std::fprintf(stderr, "%s holds no state of this grid\n", path.c_str());
        std::exit(2);
    }
    f.p.upload(std::vector<T>(single.begin(), single.end()));
    f.set_velocity(velocity);
    f.time = header.time;
    return header;
}

double median(std::vector<double> values) {
    std::sort(values.begin(), values.end());
    const std::size_t m = values.size() / 2;
    return values.size() % 2 ? values[m] : 0.5 * (values[m - 1] + values[m]);
}

template <class T>
void add_common(record& r, const flow<T>& f, const room& room_, std::size_t free_before) {
    r.add_list("grid", f.g.n);
    r.add("cell_size", f.g.h);
    r.add("fluid_cells", f.fluid_cells);
    r.add("supply_flow", room_.supply_flow);
    r.add("return_speed", room_.return_speed);
    r.add("free_bytes_at_start", double(free_before));
    r.add("bytes_per_cell", double(device_bytes()) / f.cells);
    r.add("levels", double(f.solver.levels.size()));
}

template <class T>
void add_mass(record& r, const flow<T>& f, const room& room_) {
    const mass_state m = f.mass();
    r.add("largest_imbalance_over_supply", m.largest / room_.supply_flow);
    r.add("summed_imbalance_over_supply", m.absolute / room_.supply_flow);
    r.add("supplied_less_leaving_over_supply",
          (f.boundary_flow(-1) - f.boundary_flow(1)) / room_.supply_flow);
}

template <class T>
void develop(const options& o, flow<T>& f, record& r, const room& room_) {
    const double courant = o.number("courant", 0.4);
    const double longest = o.number("longest", 40.0), shortest = o.number("shortest", 7.0);
    std::array<std::vector<double>, 3> start = f.g.boundary;
    const auto words = f.g.face_words();
    std::mt19937_64 random(125);
    std::uniform_real_distribution<double> disturbance(-start_disturbance, start_disturbance);
    f.g.each([&](int i, int j, int k, int c) {
        for (int d = 0; d < 3; ++d) {
            if (is_solved(words[c], d)) start[d][f.g.face(d, i, j, k)] = disturbance(random);
        }
    });
    f.set_velocity(start);
    // The first solve turns still air into the flow the openings force at once. Its
    // pressure is that impulse over the time step and says nothing of the next
    // step's, so it is dropped. The time step then grows from a small one, by at
    // most a tenth a step, to the Courant number asked for.
    const double first_dt = 1e-3;
    f.step(first_dt);
    check(cudaMemset(f.p.data, 0, sizeof(T) * std::size_t(f.cells)), "memset");
    // Windows of one simulated second. The work has levelled off when the mean of
    // the last three windows' cycles per step is within 5 percent of the three
    // before, and the supply air has had time to cross the room's height.
    std::vector<double> cycles, energies, speeds, step_counts, most;
    double dt = first_dt, wanted = first_dt;
    long steps = 1;
    const double begun = date_seconds();
    bool level = false, grown = false;
    while (!level && f.time < longest) {
        const double window_end = std::floor(f.time + 1e-9) + 1.0;
        long window_steps = 0, window_cycles = 0;
        double energy = 0.0, speed = 0.0;
        int samples = 0, worst = 0;
        while (f.time < window_end) {
            // The speeds rise fast at first and are read every step.
            if (cycles.empty() || window_steps % 20 == 0) {
                const room_state s = f.state();
                wanted = courant * f.g.h / s.speed_sum;
                // Forty times the fastest air a return draws: no flow of this room's.
                grown = !(s.speed_sum < 40.0 * room_.return_speed);
                if (grown) break;
                energy += s.kinetic_energy;
                speed += s.speed_sum;
                ++samples;
            }
            dt = std::min(1.1 * dt, wanted);
            const step_report report = f.step(dt);
            window_cycles += report.cycles;
            worst = std::max(worst, report.most_cycles);
            ++window_steps;
        }
        if (grown) break;
        steps += window_steps;
        cycles.push_back(double(window_cycles) / window_steps);
        energies.push_back(energy / samples);
        speeds.push_back(speed / samples);
        step_counts.push_back(double(window_steps));
        most.push_back(worst);
        const std::size_t w = cycles.size();
        if (w >= 6 && f.time >= shortest) {
            const double last = cycles[w - 1] + cycles[w - 2] + cycles[w - 3];
            const double before = cycles[w - 4] + cycles[w - 5] + cycles[w - 6];
            level = std::fabs(last - before) <= 0.05 * before;
        }
    }
    const std::size_t w = cycles.size();
    state_header header{{f.g.n[0], f.g.n[1], f.g.n[2]}, f.time, 0.0, 0.0};
    if (grown || w < 3) {
        write_state(f, header, o.text("state", "state.bin"));
        std::fprintf(stderr, "room125: the flow grew without bound at %g s\n", f.time);
        std::exit(4);
    }
    for (std::size_t m = w - 3; m < w; ++m) {
        header.speed_sum += speeds[m] / 3.0;
        header.energy += energies[m] / 3.0;
    }
    write_state(f, header, o.text("state", "state.bin"));
    r.add("levelled", level ? 1.0 : 0.0);
    r.add("simulated_seconds", f.time);
    r.add("steps", double(steps));
    r.add("wall_seconds", date_seconds() - begun);
    r.add("speed_sum", header.speed_sum);
    r.add("energy", header.energy);
    r.add_list("window_cycles_per_step", cycles);
    r.add_list("window_most_cycles", most);
    r.add_list("window_energy", energies);
    r.add_list("window_speed_sum", speeds);
    r.add_list("window_steps", step_counts);
}

template <class T>
void tolerance(const options& o, flow<T>& f, const state_header& start, record& r,
               const room& room_) {
    const int steps = o.integer("steps", 100), kept = steps / 2;
    const double dt = o.number("courant", 0.4) * f.g.h / start.speed_sum;
    std::vector<double> cycles, largest, summed;
    int most = 0;
    f.divide = true;
    for (int s = 0; s < steps; ++s) {
        if (s == steps - kept) f.spent = {};
        const step_report report = f.step(dt);
        if (s < steps - kept) continue;
        cycles.push_back(report.cycles);
        most = std::max(most, report.most_cycles);
        const mass_state m = f.mass();
        largest.push_back(m.largest / room_.supply_flow);
        summed.push_back(m.absolute / room_.supply_flow);
    }
    double total = 0.0;
    for (const double c : cycles) total += c;
    r.add("dt", dt);
    r.add("steps_kept", kept);
    r.add("cycles_per_step", total / kept);
    r.add("most_cycles_in_a_solve", most);
    r.add("pressure_seconds_per_step", f.spent.pressure / kept);
    r.add("largest_imbalance_median", median(largest));
    r.add("largest_imbalance_worst", *std::max_element(largest.begin(), largest.end()));
    r.add("summed_imbalance_median", median(summed));
    r.add("summed_imbalance_worst", *std::max_element(summed.begin(), summed.end()));
    add_mass(r, f, room_);
}

template <class T>
void courant(const options& o, flow<T>& f, const state_header& start, record& r) {
    const int steps = o.integer("steps", 2000), every = 10;
    const double dt = o.number("courant", 0.4) * f.g.h / start.speed_sum;
    std::vector<double> energies, speeds;
    long cycles = 0;
    int done = 0, most = 0;
    bool blown = false;
    while (done < steps && !blown) {
        const step_report report = f.step(dt);
        cycles += report.cycles;
        most = std::max(most, report.most_cycles);
        ++done;
        if (done % every == 0) {
            const room_state s = f.state();
            energies.push_back(s.kinetic_energy);
            speeds.push_back(s.speed_sum);
            blown = !(s.kinetic_energy < 10.0 * start.energy) ||
                    !(s.speed_sum < 10.0 * start.speed_sum);
        }
    }
    const auto mean = [](const std::vector<double>& v, double from, double to) {
        double sum = 0.0;
        const std::size_t a = std::size_t(from * double(v.size()));
        const std::size_t b = std::size_t(to * double(v.size()));
        for (std::size_t m = a; m < b; ++m) sum += v[m];
        return sum / double(b - a);
    };
    r.add("dt", dt);
    r.add("steps", done);
    r.add("blown_up", blown ? 1.0 : 0.0);
    r.add("cycles_per_step", double(cycles) / done);
    r.add("most_cycles_in_a_solve", most);
    r.add("start_energy", start.energy);
    r.add("start_speed_sum", start.speed_sum);
    if (!blown) {
        std::vector<double> quarters_energy, quarters_speed;
        for (int q = 0; q < 4; ++q) {
            quarters_energy.push_back(mean(energies, 0.25 * q, 0.25 * (q + 1)));
            quarters_speed.push_back(mean(speeds, 0.25 * q, 0.25 * (q + 1)));
        }
        r.add_list("energy_by_quarter", quarters_energy);
        r.add_list("speed_sum_by_quarter", quarters_speed);
        r.add("largest_speed_sum", *std::max_element(speeds.begin(), speeds.end()));
        r.add("mean_courant", dt / f.g.h * mean(speeds, 0.0, 1.0));
    }
}

template <class T>
void time_steps(const options& o, flow<T>& f, const state_header& start, record& r,
                const room& room_) {
    const double dt = o.number("courant", 0.4) * f.g.h / start.speed_sum;
    const int stretches = o.integer("stretches", 5);
    const double shortest = o.number("shortest", 1.0);
    const int fewest = o.integer("fewest", 5);

    // Steps until `enough` seconds have passed and at least `least` are taken.
    struct stretch {
        double seconds, monotonic;
        int steps;
        long cycles;
    };
    const auto run = [&](double enough, int least) {
        wait_for_device();
        const double begun = date_seconds(), begun_monotonic = monotonic_seconds();
        stretch s{0.0, 0.0, 0, 0};
        while (s.steps < least || s.monotonic < enough) {
            s.cycles += f.step(dt).cycles;
            ++s.steps;
            wait_for_device();
            s.monotonic = monotonic_seconds() - begun_monotonic;
        }
        s.seconds = date_seconds() - begun;
        return s;
    };
    run(1.5, 5);  // the device busy for over a second, and the state in this precision
    std::vector<double> whole, monotonic, cycles;
    for (int m = 0; m < stretches; ++m) {
        const stretch s = run(shortest, fewest);
        whole.push_back(s.seconds / s.steps);
        monotonic.push_back(s.monotonic / s.steps);
        cycles.push_back(double(s.cycles) / s.steps);
    }
    // The parts, from stretches of their own: the device is waited for at the end
    // of each part.
    f.divide = true;
    std::vector<double> eddy, momentum, pressure, correction;
    for (int m = 0; m < stretches; ++m) {
        f.spent = {};
        const int steps = run(shortest, fewest).steps;
        eddy.push_back(f.spent.eddy / steps);
        momentum.push_back(f.spent.momentum / steps);
        pressure.push_back(f.spent.pressure / steps);
        correction.push_back(f.spent.correction / steps);
    }
    f.divide = false;
    // The carried quantity: passes of the limited scheme at a Courant number of 0.4.
    const double carry_dt = 0.4 * f.g.h / start.speed_sum;
    std::vector<double> carried;
    for (int m = 0; m < stretches; ++m) {
        const double begun = date_seconds(), begun_monotonic = monotonic_seconds();
        int passes = 0;
        while (passes < 10 || monotonic_seconds() - begun_monotonic < 0.5 * shortest) {
            for (int q = 0; q < 5; ++q) f.carry(carry_dt, 1.0);
            passes += 5;
            wait_for_device();
        }
        carried.push_back((date_seconds() - begun) / passes);
    }
    const T* c = f.c.data;
    const auto most = reduce<1, largest_of>(
        f.cells, [=] __device__(int q, double* s) { s[0] = double(c[q]); });
    const auto below = reduce<1, largest_of>(
        f.cells, [=] __device__(int q, double* s) { s[0] = c[q] < 0 ? -double(c[q]) : 0.0; });
    r.add("dt", dt);
    r.add_list("step_seconds", whole);
    r.add_list("step_seconds_monotonic", monotonic);
    r.add_list("cycles_per_step", cycles);
    r.add_list("eddy_seconds", eddy);
    r.add_list("momentum_seconds", momentum);
    r.add_list("pressure_seconds", pressure);
    r.add_list("correction_seconds", correction);
    r.add_list("carried_pass_seconds", carried);
    r.add("carried_most", most.value[0]);
    r.add("carried_below_zero", below.value[0]);
    add_mass(r, f, room_);
}

// The velocity at the cell centres of one plane, u, v, w in turn, NaN in a box.
template <class T>
void write_slices(const flow<T>& f, const std::string& path, int row_y, int row_z) {
    std::array<std::vector<T>, 3> u;
    for (int d = 0; d < 3; ++d) u[d] = f.u[d].download();
    std::ofstream file(path, std::ios::binary);
    const auto put = [&](int i, int j, int k) {
        for (int d = 0; d < 3; ++d) {
            const float value =
                f.g.fluid(i, j, k)
                    ? 0.5f * float(u[d][f.g.face(d, i, j, k)] +
                                   u[d][f.g.face(d, i + (d == 0), j + (d == 1), k + (d == 2))])
                    : NAN;
            file.write(reinterpret_cast<const char*>(&value), sizeof value);
        }
    };
    for (int k = 0; k < f.g.n[2]; ++k) {
        for (int i = 0; i < f.g.n[0]; ++i) put(i, row_y, k);
    }
    for (int j = 0; j < f.g.n[1]; ++j) {
        for (int i = 0; i < f.g.n[0]; ++i) put(i, j, row_z);
    }
}

template <class T>
void long_run(const options& o, flow<T>& f, const state_header& start, record& r,
              const room& room_) {
    const double dt = o.number("courant", 0.4) * f.g.h / start.speed_sum;
    const double length = 60.0 * o.number("minutes", 20.0), every = 15.0;
    std::vector<double> at, rate, energies, speeds, cycles, dates;
    const double begun = monotonic_seconds(), begun_date = date_seconds();
    long steps = 0;
    while (monotonic_seconds() - begun < length) {
        wait_for_device();
        const double from = date_seconds(), from_monotonic = monotonic_seconds();
        int taken = 0;
        long solved = 0;
        while (monotonic_seconds() - from_monotonic < every) {
            solved += f.step(dt).cycles;
            ++taken;
        }
        wait_for_device();
        rate.push_back((date_seconds() - from) / taken);
        steps += taken;
        const room_state s = f.state();
        at.push_back(date_seconds() - begun_date);
        dates.push_back(from);
        energies.push_back(s.kinetic_energy);
        speeds.push_back(s.speed_sum);
        cycles.push_back(double(solved) / taken);
        if (!(s.kinetic_energy < 100.0)) break;
    }
    const int row_y = int(o.number("slice_y", 3.5) / f.g.h);
    const int row_z = int(o.number("slice_z", 1.0) / f.g.h);
    write_slices(f, o.text("slices", "slices.bin"), row_y, row_z);
    r.add("dt", dt);
    r.add("steps", double(steps));
    r.add("wall_seconds", date_seconds() - begun_date);
    r.add("simulated_seconds", f.time - start.time);
    r.add("start_energy", start.energy);
    r.add("start_speed_sum", start.speed_sum);
    r.add("slice_row_y", row_y);
    r.add("slice_row_z", row_z);
    r.add_list("window_date", dates);
    r.add_list("window_end", at);
    r.add_list("window_step_seconds", rate);
    r.add_list("window_cycles_per_step", cycles);
    r.add_list("window_energy", energies);
    r.add_list("window_speed_sum", speeds);
    add_mass(r, f, room_);
}

template <class T>
int run(const options& o) {
    wait_for_device();
    std::size_t free_bytes = 0, total_bytes = 0;
    check(cudaMemGetInfo(&free_bytes, &total_bytes), "memory");
    const double begun = date_seconds();
    const room room_ = read_room(o.text("room", "room125.txt"), o.integer("cells", 160));
    flow<T> f;
    f.solver.conjugate = o.text("solver", "cg") == "cg";
    f.solver.sweeps = o.integer("sweeps", 1);
    f.solver.relaxation = o.number("relaxation", 1.0);
    f.build(room_.g, kinematic_viscosity, smagorinsky_constant, -1.0);
    f.method = o.text("scheme", "ab2") == "rk3" ? scheme::three_stage : scheme::two_step;
    f.rtol = o.number("rtol", 1e-4);
    record r(o, "room125");
    add_common(r, f, room_, free_bytes);
    if (o.mode == "develop") {
        develop(o, f, r, room_);
    } else {
        const state_header start = read_state(f, o.text("state", "state.bin"));
        r.add("state_speed_sum", start.speed_sum);
        r.add("state_time", start.time);
        if (o.mode == "tolerance") tolerance(o, f, start, r, room_);
        else if (o.mode == "courant") courant(o, f, start, r);
        else if (o.mode == "time") time_steps(o, f, start, r, room_);
        else if (o.mode == "long") long_run(o, f, start, r, room_);
        else return 2;
    }
    r.add("program_seconds", date_seconds() - begun);
    r.write(o);
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    const options o(argc, argv);
    const int status = o.text("precision", "single") == "double" ? run<double>(o) : run<float>(o);
    if (status == 2) std::fprintf(stderr, "room125: no mode '%s'\n", o.mode.c_str());
    return status;
}
