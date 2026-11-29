#!/usr/bin/env bash
# Prompt 98, item 1: the toolchain's test, and each flag of the parity set planted
# wrong in a copy of core/ (docs/reports/phase6_cuda_design.md, T2).
#
#   bash docs/reports/probe98/plants98.sh
#
# Builds the checkout's core with CFD_CORE_CUDA ON and runs CTest's `cuda` label;
# runs the test program with no device visible; then, for each plant, copies
# core/ to ~/scratch98/plant_NAME, changes one flag in its CMakeLists.txt, builds
# the test program there and runs it. Writes results/builder98/plants/plants.json.
set -u
ROOT=/mnt/c/Users/tomat/Projects/cfd_clean_room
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
ctest --test-dir "$BUILD" -L cuda > "$OUT/ctest.log" 2>&1
CTEST=$(grep -E 'tests passed' "$OUT/ctest.log" | sed 's/^ *//')
CUDA_VISIBLE_DEVICES="" "$BUILD/cfdcore_cuda_tests" > "$OUT/no_device.log" 2>&1
# gtest names each skipped test twice (as it runs and in the closing list): count names.
SKIPPED=$(grep -E '^\[  SKIPPED \] CudaDevice\.' "$OUT/no_device.log" | sed -E 's/^\[  SKIPPED \] (CudaDevice\.[A-Za-z]+).*/\1/' | sort -u | wc -l)
REASON=$(grep -m1 '^no CUDA device' "$OUT/no_device.log")
TOTAL=$(grep -m1 -oE '[0-9]+ tests? from [0-9]+ test suites? ran' "$OUT/no_device.log" | grep -oE '^[0-9]+')

plant() {
    name=$1; from=$2; to=$3
    tree=$HOME/scratch98/plant_$name
    rm -rf "$tree"; mkdir -p "$tree"; cp -r "$ROOT/core/." "$tree/"
    if ! grep -q -- "$from" "$tree/CMakeLists.txt"; then
        echo "$name|$from -> $to|ABSENT" >> "$OUT/plants.txt"; return
    fi
    sed -i "s/$from/$to/" "$tree/CMakeLists.txt"
    cmake -S "$tree" -B "$tree/build" -G Ninja -DCFD_CORE_CUDA=ON -DCFD_CORE_PYTHON=OFF \
        -DCMAKE_CUDA_COMPILER=$NVCC > /dev/null 2>&1
    if ! cmake --build "$tree/build" --target cfdcore_cuda_tests > /dev/null 2>&1; then
        echo "$name|$from -> $to|BUILD FAILED" >> "$OUT/plants.txt"; rm -rf "$tree"; return
    fi
    failed=$("$tree/build/cfdcore_cuda_tests" 2>&1 | grep -E '^\[  FAILED  \] CudaDevice' | sed -E 's/^\[  FAILED  \] CudaDevice\.([A-Za-z]+).*/\1/' | sort -u | paste -sd, -)
    echo "$name|$from -> $to|$failed" >> "$OUT/plants.txt"
    rm -rf "$tree"
}
: > "$OUT/plants.txt"
plant fmad_true "--fmad=false" "--fmad=true"
plant prec_div_false "--prec-div=true" "--prec-div=false"
plant prec_sqrt_false "--prec-sqrt=true" "--prec-sqrt=false"
plant ftz_true "--ftz=false" "--ftz=true"
plant fast_math_added "--ftz=false" "--ftz=false --use_fast_math"
plant fast_math_alone "-O2 --fmad=false --prec-div=true --prec-sqrt=true --ftz=false" "-O2 --use_fast_math"

$PY - "$OUT" "$COMMIT" "$CTEST" "$SKIPPED of $TOTAL skipped: $REASON" <<'EOF'
import json, sys
from pathlib import Path
out, commit, ctest, no_device = sys.argv[1:5]
plants = []
for line in Path(out, "plants.txt").read_text().splitlines():
    name, change, failed = line.split("|")
    plants.append({"name": name, "change": change, "failed": [f for f in failed.split(",") if f]})
record = {"commit": commit, "ctest": ctest, "no_device": no_device, "plants": plants}
Path(out, "plants.json").write_text(json.dumps(record, indent=1) + "\n")
print(json.dumps(record, indent=1))
EOF
