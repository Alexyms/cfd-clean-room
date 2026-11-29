#!/usr/bin/env bash
# Prompt 98, item 1, and prompt 98b: the toolchain's test, and defects planted in
# the code the report's claims rest on (docs/reports/phase6_cuda_design.md, T2 and
# T2b).
#
#   bash docs/reports/probe98/plants98.sh
#
# Builds the checkout's core with CFD_CORE_CUDA ON and runs CTest's `cuda` label
# with CFD_REQUIRE_CUDA=1, so that a test that skipped would fail and the count of
# tests run is the count of tests listed; runs the test program with no device
# visible, skipping and then required. Then, for each plant of T2, copies core/ to
# ~/scratch98/plant_NAME, changes one text in it (swap98.py: found exactly once),
# builds the test program there and runs it. For T2b it keeps one copy of the
# parity probe and of core/ in ~/scratch98/probe_plants, changes a text of the
# probe's sources, builds parity98 and runs it on its own planted sets (an empty
# manifest); a plant is caught when the program refuses to run or reports a
# difference on the planted special values. Writes results/builder98/plants/plants.json.
set -u
ROOT=/mnt/c/Users/tomat/Projects/cfd_clean_room
HERE=$ROOT/docs/reports/probe98
NVCC=/usr/local/cuda-13.3/bin/nvcc
OUT=$ROOT/results/builder98/plants
BUILD=$HOME/build/probe98-cuda-test
mkdir -p "$OUT"
cd "$ROOT"
PY=$HOME/.venvs/cfd_clean_room/bin/python
COMMIT=$(cd "$ROOT" && $PY -c "import sys; sys.path.insert(0, 'docs/reports/probe98'); import probe98; print(probe98.commit())")

cmake -S core -B "$BUILD" -G Ninja -DCFD_CORE_CUDA=ON -DCFD_CORE_PYTHON=OFF -DCFD_CORE_WERROR=ON \
    -DCMAKE_CUDA_COMPILER=$NVCC > "$OUT/ctest_build.log" 2>&1
cmake --build "$BUILD" >> "$OUT/ctest_build.log" 2>&1
CFD_REQUIRE_CUDA=1 ctest --test-dir "$BUILD" -L cuda > "$OUT/ctest.log" 2>&1
CTEST="$(grep -E 'tests passed' "$OUT/ctest.log" | sed 's/^ *//'); $(grep -cE 'Test +#[0-9]+: .*Passed' "$OUT/ctest.log") listed Passed, CFD_REQUIRE_CUDA=1"
CUDA_VISIBLE_DEVICES="" "$BUILD/cfdcore_cuda_tests" > "$OUT/no_device.log" 2>&1
# gtest names each skipped test twice (as it runs and in the closing list): count names.
SKIPPED=$(grep -E '^\[  SKIPPED \] CudaDevice\.' "$OUT/no_device.log" | sed -E 's/^\[  SKIPPED \] (CudaDevice\.[A-Za-z]+).*/\1/' | sort -u | wc -l)
REASON=$(grep -m1 '^no CUDA device' "$OUT/no_device.log")
TOTAL=$(grep -m1 -oE '[0-9]+ tests? from [0-9]+ test suites? ran' "$OUT/no_device.log" | grep -oE '^[0-9]+')
CUDA_VISIBLE_DEVICES="" CFD_REQUIRE_CUDA=1 "$BUILD/cfdcore_cuda_tests" > "$OUT/no_device_required.log" 2>&1
REQUIRED_FAILED=$(grep -E '^\[  FAILED  \] CudaDevice\.' "$OUT/no_device_required.log" | sed -E 's/^\[  FAILED  \] (CudaDevice\.[A-Za-z]+).*/\1/' | sort -u | wc -l)

# plant NAME FILE FROM TO CHANGE [VAR=VALUE ...]: FILE is relative to core/.
plant() {
    name=$1; file=$2; from=$3; to=$4; change=$5; shift 5
    tree=$HOME/scratch98/plant_$name
    rm -rf "$tree"; mkdir -p "$tree"; cp -r "$ROOT/core/." "$tree/"
    if ! $PY "$HERE/swap98.py" "$tree/$file" "$from" "$to" 2> /dev/null; then
        echo "$name|$change|ABSENT|0" >> "$OUT/plants.txt"; rm -rf "$tree"; return
    fi
    cmake -S "$tree" -B "$tree/build" -G Ninja -DCFD_CORE_CUDA=ON -DCFD_CORE_PYTHON=OFF \
        -DCMAKE_CUDA_COMPILER=$NVCC > /dev/null 2>&1
    if ! cmake --build "$tree/build" --target cfdcore_cuda_tests > /dev/null 2>&1; then
        echo "$name|$change|BUILD FAILED|0" >> "$OUT/plants.txt"; rm -rf "$tree"; return
    fi
    ran=$(env "$@" "$tree/build/cfdcore_cuda_tests" 2>&1)
    failed=$(echo "$ran" | grep -E '^\[  FAILED  \] CudaDevice' | sed -E 's/^\[  FAILED  \] CudaDevice\.([A-Za-z]+).*/\1/' | sort -u | paste -sd, -)
    skipped=$(echo "$ran" | grep -E '^\[  SKIPPED \] CudaDevice\.' | sed -E 's/^\[  SKIPPED \] (CudaDevice\.[A-Za-z]+).*/\1/' | sort -u | wc -l)
    echo "$name|$change|$failed|$skipped" >> "$OUT/plants.txt"
    rm -rf "$tree"
}
: > "$OUT/plants.txt"
CM=CMakeLists.txt
DEV=cuda/src/device.cu
# The parity set's flags, each planted wrong (prompt 98).
plant fmad_true $CM "--fmad=false --prec-div" "--fmad=true --prec-div" "--fmad=false -> --fmad=true"
plant prec_div_false $CM "--prec-div=true --prec-sqrt" "--prec-div=false --prec-sqrt" "--prec-div=true -> --prec-div=false"
plant prec_sqrt_false $CM "--prec-sqrt=true --ftz" "--prec-sqrt=false --ftz" "--prec-sqrt=true -> --prec-sqrt=false"
plant ftz_true $CM $'--ftz=false\n' $'--ftz=true\n' "--ftz=false -> --ftz=true"
plant fast_math_added $CM $'--ftz=false\n' $'--ftz=false --use_fast_math\n' "--ftz=false -> --ftz=false --use_fast_math"
plant fast_math_alone $CM "-O2 --fmad=false --prec-div=true --prec-sqrt=true --ftz=false" "-O2 --use_fast_math" "-O2 --fmad=false --prec-div=true --prec-sqrt=true --ftz=false -> -O2 --use_fast_math"
# The device module's refusal, one input at a time, and an empty call (prompt 98b).
plant refusal_first_unchecked $DEV "a.size() != n || b.size() != n" "b.size() != n" "the check on the first input removed"
plant refusal_second_unchecked $DEV "a.size() != n || b.size() != n" "a.size() != n" "the check on the second input removed"
plant refusal_third_unchecked $DEV "|| c.size() != n) {" ") {" "the check on the third input removed"
plant empty_call_launches $DEV $'    if (n == 0) {\n        return;\n    }\n' "" "the early return of an empty call removed"
# A device wrongly reported absent: skipped as before, failed under CFD_REQUIRE_CUDA=1.
absent_from=$'    info.available = true;\n'
absent_to=$'    info.available = false;\n    info.reason = "planted";\n'
plant device_absent_skipping $DEV "$absent_from" "$absent_to" "the query reports no device, CFD_REQUIRE_CUDA unset" CFD_REQUIRE_CUDA=
plant device_absent_required $DEV "$absent_from" "$absent_to" "the query reports no device, CFD_REQUIRE_CUDA=1" CFD_REQUIRE_CUDA=1

# The parity probe's comparison against defects planted in the probe (T2b).
PT=$HOME/scratch98/probe_plants
rm -rf "$PT"; mkdir -p "$PT/docs/reports/probe98"; cp -r "$ROOT/core" "$PT/core"
SOURCES="CMakeLists.txt kernels98.cu kernels98.hpp parity98.cpp device98.cu"
restore() { for f in $SOURCES; do cp "$HERE/$f" "$PT/docs/reports/probe98/$f"; done; }
restore
PROBE_OK=1
cmake -S "$PT/docs/reports/probe98" -B "$PT/build" -G Ninja -DCMAKE_CUDA_COMPILER=$NVCC \
    -DCFD_CORE_WERROR=ON > "$OUT/probe_plants_build.log" 2>&1 || PROBE_OK=0
: > "$OUT/probe_plants.txt"
# probe_plant NAME CHANGE [FILE FROM TO ...]: FILE is in the probe's folder.
probe_plant() {
    name=$1; change=$2; shift 2
    restore
    args=()
    while [ $# -gt 0 ]; do args+=("$PT/docs/reports/probe98/$1" "$2" "$3"); shift 3; done
    if [ ${#args[@]} -gt 0 ] && ! $PY "$HERE/swap98.py" "${args[@]}" 2> /dev/null; then
        echo "$name|$change|ABSENT|-" >> "$OUT/probe_plants.txt"; return
    fi
    if [ $PROBE_OK = 0 ] || ! cmake --build "$PT/build" --target parity98 >> "$OUT/probe_plants_build.log" 2>&1; then
        echo "$name|$change|BUILD FAILED|-" >> "$OUT/probe_plants.txt"; return
    fi
    "$PT/build/parity98" /dev/null "$OUT/probe_plant_$name.json" > /dev/null 2>&1
    code=$?
    differ=$($PY -c "
import json, sys
try:
    sets = json.load(open(sys.argv[1]))['sets']
    print(next(s['differ'] for s in sets if s['name'] == 'planted special values'))
except Exception:
    print('-')
" "$OUT/probe_plant_$name.json")
    rm -f "$OUT/probe_plant_$name.json"
    echo "$name|$change|exit $code|$differ" >> "$OUT/probe_plants.txt"
}
probe_plant unplanted_start "no change"
probe_plant minimum_tie_first "np_minimum returns its first argument on a tie" \
    kernels98.cu "return (a < b || a != a) ? a : b;" "return (a <= b || a != a) ? a : b;"
probe_plant maximum_tie_first "np_maximum returns its first argument on a tie" \
    kernels98.cu "return (a > b || a != a) ? a : b;" "return (a >= b || a != a) ? a : b;"
probe_plant comparison_blind_to_zero_sign "the comparison does not count the sign of a zero, and np_minimum's tie is planted" \
    parity98.cpp $'    if (device == 0.0 && host == 0.0) {\n        return kind::zero_sign;' $'    if (device == 0.0 && host == 0.0) {\n        return kind::same;' \
    kernels98.cu "return (a < b || a != a) ? a : b;" "return (a <= b || a != a) ? a : b;"
probe_plant comparison_blind_to_nan_bits "the comparison does not count the payload of a NaN" \
    parity98.cpp $'    if (std::isnan(device) && std::isnan(host)) {\n        return kind::nan_bits;' $'    if (std::isnan(device) && std::isnan(host)) {\n        return kind::same;'
probe_plant comparison_blind_to_non_finite "the comparison does not count a NaN or an infinity against another value" \
    parity98.cpp $'    if (!std::isfinite(device) || !std::isfinite(host)) {\n        return kind::non_finite;' $'    if (!std::isfinite(device) || !std::isfinite(host)) {\n        return kind::same;'
probe_plant comparison_reports_zero_as_units "the comparison divides a difference from zero by a spacing" \
    parity98.cpp $'    if (std::fpclassify(host) != FP_NORMAL) {\n        return kind::not_in_units;' $'    if (std::fpclassify(host) != FP_NORMAL) {\n        return kind::units;'
probe_plant unplanted_end "no change"

$PY - "$OUT" "$COMMIT" "$CTEST" "$SKIPPED of $TOTAL skipped: $REASON" "$REQUIRED_FAILED of $TOTAL failed" <<'EOF'
import json, sys
from pathlib import Path
out, commit, ctest, no_device, no_device_required = sys.argv[1:6]
plants = []
for line in Path(out, "plants.txt").read_text().splitlines():
    name, change, failed, skipped = line.split("|")
    plants.append({"name": name, "change": change, "failed": [f for f in failed.split(",") if f],
                   "skipped": int(skipped)})
probe_plants = []
for line in Path(out, "probe_plants.txt").read_text().splitlines():
    name, change, outcome, differ = line.split("|")
    probe_plants.append({"name": name, "change": change, "outcome": outcome, "differ": differ})
record = {"commit": commit, "ctest": ctest, "no_device": no_device,
          "no_device_required": no_device_required, "plants": plants, "probe_plants": probe_plants}
Path(out, "plants.json").write_text(json.dumps(record, indent=1) + "\n")
print(json.dumps(record, indent=1))
EOF
