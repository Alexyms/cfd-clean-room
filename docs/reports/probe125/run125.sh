#!/usr/bin/env bash
# Prompt 125's programs under WSL2, from the checkout's root.
#
#   bash docs/reports/probe125/run125.sh build
#   bash docs/reports/probe125/run125.sh PROGRAM ARGUMENTS...
#
# Build trees and flow states stay on the Linux file system; records are appended
# to the file that --out names. PROBE125_COMMIT is written into every record; git
# is asked for it on the Windows side and handed in, or read here from .git.
set -euo pipefail
cd "$(dirname "$0")/../../.."
build="$HOME/build/probe125"
if [[ "$1" == build ]]; then
    cmake -S docs/reports/probe125 -B "$build" -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.3/bin/nvcc > "$build.log" 2>&1 ||
        { cat "$build.log"; exit 1; }
    cmake --build "$build" -j 7 2>&1
    exit
fi
program="$1"
shift
head="$(cat .git/HEAD)"
if [[ "$head" == ref:* ]]; then head="$(cat ".git/${head#ref: }")"; fi
PROBE125_COMMIT="${PROBE125_COMMIT:-$head}" "$build/$program" "$@"
