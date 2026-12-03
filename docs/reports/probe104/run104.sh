#!/usr/bin/env bash
# Prompt 104's Python under WSL2: the Linux environment, one BLAS thread, NumPy's
# AVX-512 loops off (ADR-017 G), from the checkout's root.
#
#   bash docs/reports/probe104/run104.sh docs/reports/probe104/probe104.py COMMAND [ARGS]
cd /mnt/c/Users/tomat/Projects/cfd_clean_room
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export NPY_DISABLE_CPU_FEATURES=X86_V4
export PYTHONPATH=${PROBE104_PYTHONPATH:-}:/mnt/c/Users/tomat/Projects/cfd_clean_room
exec ~/.venvs/cfd_clean_room/bin/python -u "$@"
