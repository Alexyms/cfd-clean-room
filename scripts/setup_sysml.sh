#!/usr/bin/env bash
# The SysML v2 toolchain's environment (ADR-019 C, prompt 111).
#
#   bash scripts/setup_sysml.sh
#
# Makes the micromamba environment `cfd-sysml` from tools/sysml/environment.lock,
# every package by URL and sha256, under $CFD_SYSML_ROOT or ~/.cfd-sysml on the
# Linux file system: the micromamba binary in bin/, its root prefix in root/.
# User space only, and nothing outside that directory is written. The OMG
# SysML v2 Pilot kernel, its Java runtime and Graphviz all come from the lock.
#
# It reaches two hosts and their download redirects: github.com for the
# micromamba release (skipped when the binary is there with the right sha256)
# and conda.anaconda.org for the packages (skipped when the environment already
# matches the lock). Running it again changes nothing.
set -euo pipefail

MICROMAMBA_VERSION=2.10.0-0
MICROMAMBA_SHA256=701f39c06f8e6a670a0e186c8479b9e5c0502a2f0cda6cef65d83bdd2875e8bd
MICROMAMBA_URL="https://github.com/mamba-org/micromamba-releases/releases/download/${MICROMAMBA_VERSION}/micromamba-linux-64"
ENV_NAME=cfd-sysml

if [ "$(id -u)" -eq 0 ]; then
    echo "setup_sysml.sh: refusing to run as root; the environment is user space only." >&2
    exit 2
fi

REPO=$(cd "$(dirname "$0")/.." && pwd)
LOCK=${CFD_SYSML_LOCK:-$REPO/tools/sysml/environment.lock}
ROOT=${CFD_SYSML_ROOT:-$HOME/.cfd-sysml}
MICROMAMBA=$ROOT/bin/micromamba
PREFIX=$ROOT/root

if [ ! -f "$LOCK" ]; then
    echo "setup_sysml.sh: lock file $LOCK not found." >&2
    exit 2
fi

sha256_of() {
    sha256sum "$1" | cut -d ' ' -f 1
}

# The lock's package URLs, sorted, without their hashes: what the environment
# is compared with. tr drops the CR a Windows checkout would add.
lock_urls() {
    tr -d '\r' < "$LOCK" | grep '^https' | sed 's/#.*$//' | sort
}

env_urls() {
    "$MICROMAMBA" env export --no-rc -r "$PREFIX" -n "$ENV_NAME" --explicit --no-md5 \
        | grep '^https' | sed 's/#.*$//' | sort
}

mkdir -p "$ROOT/bin"
if [ -f "$MICROMAMBA" ] && [ "$(sha256_of "$MICROMAMBA")" = "$MICROMAMBA_SHA256" ]; then
    echo "micromamba $MICROMAMBA_VERSION present, sha256 as pinned."
else
    echo "fetching micromamba $MICROMAMBA_VERSION"
    # CFD_SYSML_TRACE=1 has curl name each host it connects to, for the record
    # of what the setup reaches (docs/reports/sysml_pilot.md).
    trace=--silent
    if [ "${CFD_SYSML_TRACE:-0}" = "1" ]; then
        trace=--verbose
    fi
    curl --fail "$trace" --show-error --location --proto '=https' --tlsv1.2 \
        --output "$MICROMAMBA.part" "$MICROMAMBA_URL"
    got=$(sha256_of "$MICROMAMBA.part")
    if [ "$got" != "$MICROMAMBA_SHA256" ]; then
        rm -f "$MICROMAMBA.part"
        echo "setup_sysml.sh: micromamba sha256 is $got, pinned $MICROMAMBA_SHA256; nothing installed." >&2
        exit 1
    fi
    chmod 755 "$MICROMAMBA.part"
    mv "$MICROMAMBA.part" "$MICROMAMBA"
fi

if [ -d "$PREFIX/envs/$ENV_NAME/conda-meta" ] && [ "$(env_urls)" = "$(lock_urls)" ]; then
    echo "environment $ENV_NAME matches the lock ($(lock_urls | wc -l) packages); nothing to do."
else
    # A partial or different environment is replaced whole: an explicit lock
    # states every package, so there is nothing to keep.
    rm -rf "$PREFIX/envs/$ENV_NAME"
    clean_lock=$(mktemp "$ROOT/lock.XXXXXX")
    trap 'rm -f "$clean_lock"' EXIT
    tr -d '\r' < "$LOCK" > "$clean_lock"
    "$MICROMAMBA" create --yes --no-rc -r "$PREFIX" -n "$ENV_NAME" --file "$clean_lock"
    if [ "$(env_urls)" != "$(lock_urls)" ]; then
        echo "setup_sysml.sh: the environment made does not match the lock." >&2
        exit 1
    fi
    echo "environment $ENV_NAME made from the lock ($(lock_urls | wc -l) packages)."
fi

# The kernel package installs its kernelspec with a public server's address as
# ISYSML_API_BASE_PATH, which its %publish, %load and %projects would use. Write
# the local discard address the tool starts the kernel with into the
# environment itself, so a notebook or any route outside the tool carries it
# too, and read it back (prompt 112). Run again it changes nothing.
"$MICROMAMBA" --no-rc run -r "$PREFIX" -n "$ENV_NAME" \
    python "$REPO/scripts/sysml_tool.py" pin-address
"$MICROMAMBA" --no-rc run -r "$PREFIX" -n "$ENV_NAME" \
    python "$REPO/scripts/sysml_tool.py" pin-address --check

"$MICROMAMBA" --no-rc run -r "$PREFIX" -n "$ENV_NAME" python --version
"$MICROMAMBA" --no-rc run -r "$PREFIX" -n "$ENV_NAME" java --version 2>&1 | head -n 1
"$MICROMAMBA" --no-rc run -r "$PREFIX" -n "$ENV_NAME" dot -V 2>&1
"$MICROMAMBA" --no-rc run -r "$PREFIX" -n "$ENV_NAME" jupyter kernelspec list 2>&1 | grep "^ *sysml "
