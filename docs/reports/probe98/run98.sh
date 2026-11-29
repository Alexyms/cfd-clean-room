#!/usr/bin/env bash
# Prompt 98's Python under WSL2: the Linux environment, one BLAS thread, NumPy's
# AVX-512 loops off (ADR-017 G), from the checkout's root.
#
#   bash docs/reports/probe98/run98.sh docs/reports/probe98/probe98.py COMMAND [ARGS]
#
# The CPU profile's runs set their own PYTHONPATH to the core copy each times;
# every other command uses the environment's installed _cfdcore.
cd /mnt/c/Users/tomat/Projects/cfd_clean_room
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export NPY_DISABLE_CPU_FEATURES=X86_V4
export PYTHONPATH=/mnt/c/Users/tomat/Projects/cfd_clean_room
exec ~/.venvs/cfd_clean_room/bin/python -u "$@"
