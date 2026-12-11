#!/usr/bin/env bash
# Run scripts/sysml_tool.py under the SysML toolchain's environment (ADR-019 C).
#
#   bash scripts/sysml_wsl.sh validate
#
# The environment is the one scripts/setup_sysml.sh makes, under
# $CFD_SYSML_ROOT or ~/.cfd-sysml. In CI the micromamba setup action makes the
# same environment from the same lock and exports MAMBA_EXE and
# MAMBA_ROOT_PREFIX, which are read when the directory is absent.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT=${CFD_SYSML_ROOT:-$HOME/.cfd-sysml}

if [ -x "$ROOT/bin/micromamba" ] && [ -d "$ROOT/root/envs/cfd-sysml" ]; then
    exec "$ROOT/bin/micromamba" --no-rc run -r "$ROOT/root" -n cfd-sysml \
        python "$SCRIPT_DIR/sysml_tool.py" "$@"
fi
if [ -n "${MAMBA_EXE:-}" ] && [ -d "${MAMBA_ROOT_PREFIX:-/nonexistent}/envs/cfd-sysml" ]; then
    exec "$MAMBA_EXE" run -r "$MAMBA_ROOT_PREFIX" -n cfd-sysml \
        python "$SCRIPT_DIR/sysml_tool.py" "$@"
fi
# The setup action's own default places, should a later step not see its variables.
if [ -x "$HOME/micromamba-bin/micromamba" ] && [ -d "$HOME/micromamba/envs/cfd-sysml" ]; then
    exec "$HOME/micromamba-bin/micromamba" run -r "$HOME/micromamba" -n cfd-sysml \
        python "$SCRIPT_DIR/sysml_tool.py" "$@"
fi
echo "sysml_wsl.sh: no cfd-sysml environment under $ROOT; run bash scripts/setup_sysml.sh" >&2
exit 2
