// The march's observation per cell and per sensor (modules `channels`,
// `arrival` and `recovery`), shared by the CPU core's blocks (channels.cpp,
// arrival.cpp, recovery.cpp) and the device's march (core/cuda/src/march.cu):
// ADR-018 G (1), prompt 102. Each is one element's arithmetic or test, the
// reference's in the reference's order, marked CFDCORE_INLINE CFDCORE_SHARED.

#pragma once

#include <cstdint>

#include "cfdcore/lanes.hpp"

namespace cfdcore::march_cells {

// The quiet NaN the reference writes where a time is not set
// (`std::numeric_limits<double>::quiet_NaN()`, by its bits, which device code
// can form).
CFDCORE_INLINE CFDCORE_SHARED double not_set() {
    return CFDCORE_BIT_CAST(double, std::uint64_t{0x7ff8000000000000ULL});
}

// Whether a time is not set (NaN).
CFDCORE_INLINE CFDCORE_SHARED bool unset(double t) { return t != t; }

// A channel's running sum with one more member's value (`total += values[j]`):
// one rounding per member, the members in the channel's order, from 0.0.
CFDCORE_INLINE CFDCORE_SHARED double channel_add(double total, double value) {
    return total + value;
}

// An arrival map's cell after an update at t (`first[above & np.isnan(first)]
// = t`, `above` being `(sums[k] >= threshold) & live`): t where the cell is live,
// not yet set and its channel at or above the threshold, else as it was.
CFDCORE_INLINE CFDCORE_SHARED double arrival_value(double sum, double threshold, lanes::mask live,
                                                   double t, double before) {
    const lanes::mask reached =
        lanes::mask_of(sum >= threshold) & live & lanes::mask_of(before != before);
    return lanes::select(reached, t, before);
}

// The local recovery field's cell after an update at t
// (`last_above[k][(sums[k] >= threshold) & live] = t`).
CFDCORE_INLINE CFDCORE_SHARED double recovery_value(double sum, double threshold, lanes::mask live,
                                                    double t, double last) {
    const lanes::mask above = lanes::mask_of(sum >= threshold) & live;
    return lanes::select(above, t, last);
}

// A within-spec start after an update at t, a channel's or the room's: kept
// while within spec (t where it was not set), not set once it is not.
CFDCORE_INLINE CFDCORE_SHARED double since_after(bool within, double since, double t) {
    return within ? (unset(since) ? t : since) : not_set();
}

// A 100:1 time after an update at t: t the first time the reading is at or
// below its target, where the target is defined; else as it was.
CFDCORE_INLINE CFDCORE_SHARED double hundred_to_one(double reading, double target, bool defined,
                                                    double when, double t) {
    return reading <= target && defined && unset(when) ? t : when;
}

// Whether the room has been within spec for the hold time: false without a
// hold or while the room is not within spec, else the last update's time less
// the start of the stretch at or above the hold.
CFDCORE_INLINE CFDCORE_SHARED bool held_at(bool has_hold, double hold, double room_since,
                                           double t) {
    if (!has_hold || unset(room_since)) {
        return false;
    }
    return t - room_since >= hold;
}

}  // namespace cfdcore::march_cells
