#!/usr/bin/env bash
# Every run of prompt 125, in order, under WSL2 with nothing else on the device.
#
#   bash docs/reports/probe125/queue125.sh PART...
#
# Parts: gate faults develop solver tolerance courant time blocks long. Records go
# to results/builder125/PART.jsonl, which a part starts afresh; flow states and
# slices to ~/b125 (slices are copied to results/builder125/). seconds.txt takes
# each part's start and end by the date clock.
set -euo pipefail
cd "$(dirname "$0")/../../.."
here=docs/reports/probe125
out=results/builder125
states="$HOME/b125"
mkdir -p "$out" "$states"
sizes=(160 320 480)

run() { bash "$here/run125.sh" "$@" --out "$out/$part.jsonl" > /dev/null; }
room() {
    local mode="$1" cells="$2"
    shift 2
    run room125 "$mode" --room "$here/room125.txt" --cells "$cells" \
        --state "$states/state$cells.bin" "$@"
}

# The gate's checks with the program named, in one precision, over three grids.
checks() {
    local suffix="$1" precision="$2" n o s
    for s in ab2 rk3; do
        for n in 32 64 128; do
            for o in 0 1 2; do
                run "gate125$suffix" vortex --cells $n --orientation $o --scheme $s \
                    --precision "$precision"
            done
            run "gate125$suffix" advection --cells $n --scheme $s --precision "$precision"
        done
    done
}

gate() {
    local n p r
    for p in double single; do
        checks "" $p
        for n in "${sizes[@]}"; do
            for r in 1e-4 1e-6; do
                run gate125 pressure --cells $n --rtol $r --precision $p
            done
        done
        for n in 32 64 128; do run gate125 carried --cells $n --precision $p; done
    done
    for s in ab2 rk3; do run gate125 time --cells 32 --scheme $s --precision double; done
    # Where rounding stops the error falling in single precision.
    for n in 256 512; do
        run gate125 vortex --cells $n --orientation 0 --scheme ab2 --precision single
    done
}

# One planted fault at a time, in the two-step scheme and double precision, and the
# mass check of the 5 cm room.
faults() {
    local f n o
    for f in 1 2 3; do
        for n in 32 64 128; do
            for o in 0 1 2; do
                run "gate125_fault$f" vortex --cells $n --orientation $o --scheme ab2 \
                    --precision double --fault $f
            done
            run "gate125_fault$f" advection --cells $n --scheme ab2 --precision double --fault $f
        done
        run "gate125_fault$f" pressure --cells 160 --rtol 1e-4 --precision double --fault $f
        run "room125_fault$f" tolerance --room "$here/room125.txt" --cells 160 \
            --state "$states/state160.bin" --rtol 1e-4 --steps 20 --precision double --fault $f
    done
}

develop() {
    local n
    for n in "${sizes[@]}"; do room develop $n --courant 0.4; done
}

# Multigrid alone against multigrid preconditioning conjugate gradients.
solver() {
    local n s k
    for n in "${sizes[@]}"; do
        for s in cg mg; do
            for k in 1 2 3; do
                room tolerance $n --solver $s --sweeps $k --rtol 1e-4 --steps 40
            done
        done
    done
}

tolerance() {
    local n p r
    for n in "${sizes[@]}"; do
        for p in single double; do
            for r in 1e-3 1e-4 1e-6; do
                room tolerance $n --precision $p --rtol $r --steps 40
            done
        done
    done
}

for part in "$@"; do
    rm -f "$out/$part.jsonl"
    begun="$(date +%s.%N)"
    "$part"
    echo "$part $begun $(date +%s.%N)" >> "$out/seconds.txt"
done
