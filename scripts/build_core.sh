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
# tests skips with its reason where no device is found. nvcc is
# $CFD_CORE_NVCC, by default the toolkit of record on this machine
# (/usr/local/cuda-13.3/bin/nvcc), called by its full path because a
# non-interactive shell may not read the profile that puts it on PATH. CI
# builds without it (ADR-017 A). The Python module is built without CUDA in
# either case: no kernel of the solver is on the device yet.
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
PYTHON=${1:-${CFD_LINUX_VENV:-$HOME/.venvs/cfd_clean_room}/bin/python}
BUILD=${CFD_CORE_BUILD:-$HOME/build/cfd-core}
CUDA=${CFD_CORE_CUDA:-OFF}

CUDA_ARGS=(-DCFD_CORE_CUDA="$CUDA")
if [ "$CUDA" = ON ]; then
    CUDA_ARGS+=(-DCMAKE_CUDA_COMPILER="${CFD_CORE_NVCC:-/usr/local/cuda-13.3/bin/nvcc}")
fi

cmake -S "$ROOT/core" -B "$BUILD" -G Ninja \
    -DPython_EXECUTABLE="$PYTHON" -DCFD_CORE_WERROR=ON "${CUDA_ARGS[@]}"
cmake --build "$BUILD"
ctest --test-dir "$BUILD" --output-on-failure --output-junit "$BUILD/ctest.xml"
"$PYTHON" -m pip install --no-build-isolation "$ROOT/core"
"$PYTHON" -c "import _cfdcore; print('_cfdcore from', _cfdcore.__file__)"
