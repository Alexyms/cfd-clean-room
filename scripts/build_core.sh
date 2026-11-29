#!/usr/bin/env bash
# Build the compiled core out of source, run CTest, and install _cfdcore into
# PYTHON's environment (ADR-017 A and D). The same steps run locally under
# WSL2 and in CI (.github/workflows/ci.yml, the core job).
#
#   bash scripts/build_core.sh [PYTHON]
#   CFD_CORE_CUDA=ON bash scripts/build_core.sh [PYTHON]
#
# PYTHON defaults to the WSL2 environment's interpreter
# (scripts/setup_linux_env.sh); the build tree to $CFD_CORE_BUILD or
# ~/build/cfd-core, on the Linux file system, never in the checkout.
#
# CFD_CORE_CUDA=ON (Phase 6 step 7) also builds the CUDA module of core/cuda/
# and its test, labelled `cuda`, which CTest runs with the rest; each of its
# tests skips with its reason where no device is found, or fails under
# CFD_REQUIRE_CUDA=1. The option is read as CMake reads it: ON, 1, TRUE, YES
# and Y turn it on, OFF, 0, FALSE, NO and N off, in either case; any other value
# is refused by name. nvcc is $CFD_CORE_NVCC, by default the toolkit of record on
# this machine (/usr/local/cuda-13.3/bin/nvcc), called by its full path
# whenever CUDA is on, because a non-interactive shell may not read the profile
# that puts it on PATH. CI builds without it (ADR-017 A). The Python module is
# built with the same value and compiler (prompt 99), so that under ON it links
# the device module and answers _cfdcore.cuda_device() from it, which
# solver.backend: cuda reads (ADR-018 J); no kernel of the solver is on the
# device yet.
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
PYTHON=${1:-${CFD_LINUX_VENV:-$HOME/.venvs/cfd_clean_room}/bin/python}
BUILD=${CFD_CORE_BUILD:-$HOME/build/cfd-core}

# The value goes to CMake as ON or OFF, and the compiler's path goes with every
# value CMake would read as true, so that the two cannot disagree.
case "$(printf '%s' "${CFD_CORE_CUDA:-OFF}" | tr '[:lower:]' '[:upper:]')" in
    ON | 1 | TRUE | YES | Y) CUDA=ON ;;
    OFF | 0 | FALSE | NO | N) CUDA=OFF ;;
    *)
        echo "build_core.sh: CFD_CORE_CUDA='$CFD_CORE_CUDA' is not a value of the option: use ON or OFF" >&2
        exit 1
        ;;
esac

CUDA_ARGS=(-DCFD_CORE_CUDA="$CUDA")
# The same two definitions for the Python module's build, as scikit-build-core
# takes them from pip.
PIP_ARGS=(--config-settings=cmake.define.CFD_CORE_CUDA="$CUDA")
if [ "$CUDA" = ON ]; then
    NVCC=${CFD_CORE_NVCC:-/usr/local/cuda-13.3/bin/nvcc}
    CUDA_ARGS+=(-DCMAKE_CUDA_COMPILER="$NVCC")
    PIP_ARGS+=(--config-settings=cmake.define.CMAKE_CUDA_COMPILER="$NVCC")
fi

cmake -S "$ROOT/core" -B "$BUILD" -G Ninja \
    -DPython_EXECUTABLE="$PYTHON" -DCFD_CORE_WERROR=ON "${CUDA_ARGS[@]}"
cmake --build "$BUILD"
ctest --test-dir "$BUILD" --output-on-failure --output-junit "$BUILD/ctest.xml"
"$PYTHON" -m pip install --no-build-isolation "${PIP_ARGS[@]}" "$ROOT/core"
"$PYTHON" -c "import _cfdcore; print('_cfdcore from', _cfdcore.__file__)"
