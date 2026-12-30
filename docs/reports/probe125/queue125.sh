#!/usr/bin/env bash
# Every run of prompt 125, in order, under WSL2 with nothing else on the device.
#
#   bash docs/reports/probe125/queue125.sh PART...
#
# Parts: gate develop faults tolerance courant alone solver time blocks long tight. Records go
# to results/builder125/PART.jsonl, which a part starts afresh; flow states and
# slices to ~/b125 (slices are copied to results/builder125/). seconds.txt takes
# each part's start and end by the date clock. A part that needs a value an earlier
# part chose asks tables125.py for it, so no measured value is typed here.
set -euo pipefail
cd "$(dirname "$0")/../../.."
here=docs/reports/probe125
out=results/builder125
states="$HOME/b125"
mkdir -p "$out" "$states"
sizes=(160 320 480)

setting() { python3 "$here/tables125.py" --setting "$@"; }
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

# Check c with multigrid alone.
alone() {
    local n p r
    for p in double single; do
        for n in "${sizes[@]}"; do
            for r in 1e-4 1e-6; do
                run gate125 pressure --cells $n --rtol $r --precision $p --solver mg
            done
        done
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
    for n in "${sizes[@]}"; do room develop $n --courant 0.8; done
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

# Each scheme at rising Courant numbers until the flow blows up; the tables read
# the growth that stops short of that.
climb() {
    local cells="$1" precision="$2" scheme="$3" c
    shift 3
    for c in "$@"; do
        room courant "$cells" --precision "$precision" --scheme "$scheme" --courant "$c" \
            --rtol "$rtol" --steps 2000
        if tail -n 1 "$out/$part.jsonl" | grep -q '"blown_up": 1'; then break; fi
    done
}

courant() {
    local rtol s c
    rtol="$(setting tolerance)"
    climb 160 single ab2 0.6 0.8 1.0 1.1 1.2 1.3 1.4
    climb 160 single rk3 2.0 2.5 3.0 3.5 4.0 4.5 5.0
    climb 160 double ab2 1.0 1.1 1.2 1.3
    climb 320 single ab2 0.8 1.0 1.1 1.2 1.3
    climb 320 single rk3 2.5 3.0 3.5 4.0 4.5
    # The largest grid is run at the Courant number it is timed at, not climbed.
    for s in ab2 rk3; do
        c="$(setting courant 480 $s)"
        climb 480 single $s "$c"
    done
}

# Named apart from its part, `time`, which is a word of the shell.
time_steps() {
    local rtol solver n p s c
    rtol="$(setting tolerance)"
    solver="$(setting solver)"
    for n in "${sizes[@]}"; do
        for s in ab2 rk3; do
            c="$(setting courant $n $s)"
            for p in single double; do
                room time $n --precision $p --scheme $s --courant "$c" --rtol "$rtol" \
                    --solver "$solver"
            done
        done
    done
}

# The timed form at the next tighter tolerance: at the timed Courant numbers the
# chosen one left more than the margin it was chosen for.
tight() {
    local solver n s c
    solver="$(setting solver)"
    for n in "${sizes[@]}"; do
        for s in ab2 rk3; do
            c="$(setting courant $n $s)"
            room time $n --precision single --scheme $s --courant "$c" --rtol 1e-4 \
                --solver "$solver"
        done
    done
}

blocks() {
    local side border
    for side in 40 16; do
        for border in 1 2; do
            run blocks125 cubes --room "$here/room125.txt" --side $side --border $border
        done
    done
}

# Twenty minutes by the clock at 2.5 cm in the form with the fewest hours, with the
# device's clock, power and temperature read every five seconds beside it.
long() {
    local rtol solver s c
    rtol="$(setting tolerance)"
    solver="$(setting solver)"
    s="$(setting scheme)"
    c="$(setting courant 320 "$s")"
    nvidia-smi --query-gpu=timestamp,clocks.sm,power.draw,temperature.gpu \
        --format=csv,noheader -l 5 > "$out/clock.csv" &
    log=$!  # not local: the trap reads it after this function has ended
    trap 'kill $log 2> /dev/null || true' EXIT
    room long 320 --precision single --scheme "$s" --courant "$c" --rtol "$rtol" \
        --solver "$solver" --minutes 20 --slices "$states/slices.bin"
    kill $log
    cp "$states/slices.bin" "$out/slices.bin"
}

for part in "$@"; do
    rm -f "$out/$part.jsonl"
    begun="$(date +%s.%N)"
    if [[ "$part" == time ]]; then time_steps; else "$part"; fi
    echo "$part $begun $(date +%s.%N)" >> "$out/seconds.txt"
done
