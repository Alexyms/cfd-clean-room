"""The tables of prompt 98's report, from the records in results/builder98/.

    python docs/reports/probe98/tables98.py           # write tables98.md
    python docs/reports/probe98/tables98.py --check   # regenerate and compare, write nothing

Every number in ``docs/reports/phase6_cuda_design.md``'s results comes from here.
The records are the JSON files ``probe98.py`` and ``plants98.sh`` write: the
build and the machine (``build.json``, ``machine.json``), the toolchain's test
and its planted flags (``plants/``), each device session (``device/``), the
captures (``capture_*.json``), the two parity programs' results (``parity/``)
and each CPU profile session (``profile/``). The tables read no run file and no
binary input, so they are made on either platform. Both modes refuse an absent
record, and records whose commits differ in a file the records were computed by
(``COMPUTED_BY``).
"""

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RESULTS = ROOT / "results" / "builder98"
TABLES = HERE / "tables98.md"

# The files a record's numbers depend on: the core (the parity programs and the
# profile's copies are built from it), the probe's programs and its runner, and
# the Python the profile and the captures run.
COMPUTED_BY = (
    "core/",
    "src/",
    "scripts/",
    "configs/",
    "docs/reports/probe98/CMakeLists.txt",
    "docs/reports/probe98/device98.cu",
    "docs/reports/probe98/kernels98.cu",
    "docs/reports/probe98/kernels98.hpp",
    "docs/reports/probe98/parity98.cpp",
    "docs/reports/probe98/probe98.py",
    "docs/reports/probe98/plants98.sh",
    "docs/reports/probe94/",
    "docs/reports/probe92/",
    "docs/reports/probe93/",
    "docs/reports/probe90/",
)
DEVICE_SESSIONS = (1, 2, 3)
PROFILE_SESSIONS = (1, 2)
GRIDS = ("80x30", "160x60", "320x120", "640x240")
CELLS = {"80x30": 2400, "160x60": 9600, "320x120": 38400, "640x240": 153600}
MARCH_STAGES = (
    "copy_and_checks",
    "fluxes",
    "update_and_boundaries",
    "implicit",
    "booking",
)
STAGE_NAMES = {
    "copy_and_checks": "copy and checks",
    "fluxes": "advective fluxes and limiter",
    "update_and_boundaries": "explicit update, source and boundary booking",
    "implicit": "implicit solve",
    "booking": "deposition and content",
    "observe": "observe (sensors, channels, arrival, recovery)",
}
FLOW_STAGES = ("momentum", "pressure", "turbulence", "correct", "stopping")
DRAM_THRESHOLD = 180e9
FP64_RATIO = 30.0

# The march's resident arrays per cell (2D, a face array counted as one value
# per cell), counted from core/include/cfdcore/transport.hpp, scalar.hpp and
# march.hpp: (what, values per cell, bytes per value, read by a class step of
# the Jacobi path). A per-class entry is counted once per class.
PER_CLASS = (
    ("inflow values per face, 2 directions", 2, 8, True),
    ("advecting velocity per face", 2, 8, False),
    ("volume flux per face", 2, 8, True),
    ("deposition per face", 2, 8, True),
    ("deposition times dt per face", 2, 8, False),
    ("conductance per face", 2, 8, True),
    ("deposition per cell", 1, 8, True),
    ("source rate", 1, 8, False),
    ("dt times the source rate", 1, 8, True),
    ("the class field", 1, 8, True),
)
SHARED = (
    ("cell volume", 1, 8, True),
    ("face areas, unit conductances, reaches (2 directions)", 8, 8, False),
    ("fluid, live, inner and SOLID-side masks", 9, 8, True),
    ("QUICK weights, 3 nodes x 2 signs x 2 directions", 12, 8, True),
    ("eddy viscosity at cells and faces", 3, 8, False),
    ("step scratch: c, c*, two advective fluxes, terms", 5, 8, True),
    ("Jacobi scratch: a_P, b, iterate, next, residual, masked dt, terms", 7, 8, True),
    ("CG scratch (not read on the Jacobi path)", 4, 8, False),
    ("free and fluid masks of the implicit solve", 2, 8, True),
)
CLASSES = 5


def git(*args: str) -> str:
    """A git command's output (git runs on Windows; on WSL it reads the same .git)."""
    return subprocess.run(
        ["git", *args], capture_output=True, text=True, check=True, cwd=ROOT
    ).stdout


def load(path: Path) -> dict:
    """A record, refused when absent."""
    if not path.exists():
        raise SystemExit(f"absent record: {path.relative_to(ROOT)}")
    return json.loads(path.read_text(encoding="utf-8"))


class Records:
    """Every record the tables read."""

    def __init__(self) -> None:
        self.build = load(RESULTS / "build.json")
        self.machine = load(RESULTS / "machine.json")
        self.plants = load(RESULTS / "plants" / "plants.json")
        self.device = {
            s: load(RESULTS / "device" / f"session_{s}.json") for s in DEVICE_SESSIONS
        }
        self.faces = load(RESULTS / "capture_faces.json")
        self.functions = load(RESULTS / "capture_functions.json")
        self.reductions = load(RESULTS / "capture_reductions.json")
        self.parity = {
            name: load(RESULTS / "parity" / f"{name}.json")
            for name in ("parity98", "parity98_fused")
        }
        self.profile: dict[int, dict[str, dict]] = {}
        self.profile_state: dict[int, dict] = {}
        for s in PROFILE_SESSIONS:
            folder = RESULTS / "profile" / f"session_{s}"
            self.profile_state[s] = load(folder / "state.json")
            runs = {}
            for path in sorted(folder.glob("*_*_*.json")):
                order, grid, kind = path.stem.split("_", 2)
                runs[f"{order}_{grid}_{kind}"] = load(path)
            self.profile[s] = runs

    def commits(self) -> dict[str, list[str]]:
        """Each commit and the records that name it."""
        out: dict[str, list[str]] = {}

        def add(commit: str, name: str) -> None:
            out.setdefault(commit, []).append(name)

        add(self.build["environment"]["commit"], "build")
        add(self.machine["environment"]["commit"], "machine")
        add(self.plants["commit"], "plants")
        for s, d in self.device.items():
            add(d["session"]["environment"]["commit"], f"device {s}")
        add(self.faces["environment"]["commit"], "capture faces")
        add(self.functions["environment"]["commit"], "capture functions")
        add(self.reductions["environment"]["commit"], "capture reductions")
        for name, p in self.parity.items():
            add(p["session"]["environment"]["commit"], name)
        for s, runs in self.profile.items():
            for key, rec in runs.items():
                add(rec["environment"]["commit"], f"profile {s} {key}")
        return out


def differing(commits: list[str]) -> list[str]:
    """The COMPUTED_BY files that differ between the first commit and any other."""
    out: list[str] = []
    for other in commits[1:]:
        names = git(
            "diff", "--name-only", commits[0], other, "--", *COMPUTED_BY
        ).split()
        out += [n for n in names if n not in out]
    return out


def plant_verdict(failed: list[str]) -> str:
    """How a planted defect of the device module fared, from the tests it failed."""
    if failed == ["ABSENT"]:
        return "pattern absent"
    if failed == ["BUILD FAILED"]:
        return "build failed"
    return "caught" if failed else "not caught"


def table(header: list[str], rows: list[list[str]]) -> list[str]:
    """A Markdown table."""
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(row) + " |" for row in rows]
    return out


def g(x: float, digits: int = 3) -> str:
    """A number to DIGITS significant figures."""
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "-"
    if isinstance(x, str):
        return x
    if 1000 <= abs(x) < 1e7:
        return f"{x:,.0f}"
    return f"{x:.{digits}g}"


def f1(x: float) -> str:
    """A number to one decimal place, with thousands separated."""
    return f"{x:,.1f}"


def spread(values: list[float]) -> str:
    """The median of medians over sessions, and their range."""
    ordered = sorted(values)
    return f"{g(ordered[len(ordered) // 2])} ({g(ordered[0])} to {g(ordered[-1])})"


# ---------------------------------------------------------------------------
# The device


def copy_rate(d: dict, key: str) -> float:
    """A copy's bandwidth, bytes per second, from its median."""
    return d["copy"]["bytes_moved"] / d["copy"][key]["median"]


def flops(d: dict, key: str) -> float:
    """A throughput kernel's operations per second, from its median."""
    f = d["flops"]
    if key.startswith("few_"):
        ops = f["few_operations"]
    elif "fp64" in key:
        ops = f["fp64_operations"]
    else:
        ops = f["fp32_operations"]
    return ops / f[key]["median"]


def predictions(r: Records) -> list[str]:
    """T0: the predictions scored."""
    rows = []
    faces = {
        n: [s for s in p["sets"] if s["kind"] == "faces"] for n, p in r.parity.items()
    }
    a_unfused = all(s["differ"] == 0 for s in faces["parity98"])
    a_fused = sum(s["differ"] for s in faces["parity98_fused"])
    rows.append(
        [
            "a",
            f"--fmad=false: {sum(s['differ'] for s in faces['parity98'])} of "
            f"{sum(s['values'] for s in faces['parity98']):,} face values differ in any bit; "
            f"--fmad=true: {a_fused:,} differ (T7)",
            "HOLDS" if a_unfused and a_fused > 0 else "FAILS",
        ]
    )
    logs = [
        s
        for s in r.parity["parity98"]["sets"]
        if s["kind"] == "function" and s["function"] == "log"
    ]
    log_differ = sum(s["differ"] for s in logs)
    largest = max(s["largest_ulps"] for s in logs)
    rows.append(
        [
            "b",
            f"{log_differ:,} of {sum(s['values'] for s in logs):,} captured logarithms "
            f"differ, the largest by {g(largest)} unit{'' if largest == 1 else 's'} in the "
            "last place (T8)",
            "HOLDS" if log_differ > 0 and largest >= 1.0 else "FAILS",
        ]
    )
    reduce_sets = [s for s in r.parity["parity98"]["sets"] if s["kind"] == "reduce"]
    same = all(s["dot_same"] and s["sum_same"] for s in reduce_sets)
    rows.append(
        [
            "c",
            f"{sum(1 for s in reduce_sets if s['dot_same'] and s['sum_same']):,} of "
            f"{len(reduce_sets):,} arrays bit for bit in both reductions (T9)",
            "HOLDS" if same else "FAILS",
        ]
    )
    copies = [copy_rate(d, "kernel_seconds") for d in r.device.values()]
    ratios = [
        flops(d, "fp32_independent_seconds") / flops(d, "fp64_independent_seconds")
        for d in r.device.values()
    ]
    d_holds = min(copies) >= DRAM_THRESHOLD and min(ratios) >= FP64_RATIO
    rows.append(
        [
            "d",
            f"copy {g(min(copies) / 1e9)} to {g(max(copies) / 1e9)} GB/s; FP32 over FP64 "
            f"{g(min(ratios))} to {g(max(ratios))} (T3, T5)",
            "HOLDS" if d_holds else "FAILS",
        ]
    )
    verdicts = []
    for s in PROFILE_SESSIONS:
        costs = march_costs(r, s)
        shares = costs["320x120"]["shares"]
        top = sorted(MARCH_STAGES, key=lambda k: shares[k], reverse=True)[:2]
        higher = all(
            costs["320x120"]["per_cell"][k] > costs["160x60"]["per_cell"][k]
            for k in top
        )
        verdicts.append((s, top, higher, costs))
    e_holds = all(v[2] for v in verdicts)
    text = "; ".join(
        f"session {s}: "
        + ", ".join(
            f"{STAGE_NAMES[k]} {g(c['320x120']['per_cell'][k] * 1e9)} ns against "
            f"{g(c['160x60']['per_cell'][k] * 1e9)}"
            for k in top
        )
        for s, top, _h, c in verdicts
    )
    rows.append(
        ["e", text + " per cell and class step (T11)", "HOLDS" if e_holds else "FAILS"]
    )
    return [
        "### T0. The predictions, scored",
        "",
        *table(["prediction", "measured", "verdict"], rows),
    ]


def toolchain(r: Records) -> list[str]:
    """T1 and T2: the machine, the toolchain and the toolchain's test."""
    b, m = r.build, r.machine
    rows = [
        ["processor", m["processor"]],
        ["logical processors", str(m["logical_processors"])],
        [
            "caches (cpu0, as Linux reads them)",
            "; ".join(
                f"L{c['level']} {c['type'].lower()} {c['size']} (shared by {c['shared_cpu_list']})"
                for c in m["caches_cpu0"]
            ),
        ],
        ["device", m["gpu"]],
        ["CUDA compiler", b["nvcc"][0]],
        ["host compiler", b["gcc"]],
        ["CMake", b["cmake"]],
        ["Python, NumPy", f"{b['environment']['python']}, {b['environment']['numpy']}"],
    ]
    objects = b["device_objects"]
    unfused = objects[0].split()
    fused = objects[1].split()
    diff = sorted(set(unfused) ^ set(fused))
    rows.append(
        [
            "the two parity builds' device flags differ by",
            ", ".join(f"`{x}`" for x in diff),
        ]
    )
    out = [
        "### T1. The machine and the toolchain",
        "",
        *table(["quantity", "value"], rows),
    ]
    plant_rows = []
    for p in r.plants["plants"]:
        plant_rows.append(
            [
                p["name"],
                p["change"],
                ", ".join(p["failed"]) or "none",
                str(p["skipped"]),
                plant_verdict(p["failed"]),
            ]
        )
    out += [
        "",
        "### T2. The toolchain's test (CTest label `cuda`), each flag of the parity set planted "
        "wrong, and the device module's refusal and device query planted wrong, in a copy of "
        "`core/`",
        "",
        f"CTest, label `cuda`: {r.plants['ctest']}. With no device visible "
        f"(`CUDA_VISIBLE_DEVICES` empty): {r.plants['no_device']}; the same with "
        f"`CFD_REQUIRE_CUDA=1`: {r.plants['no_device_required']}.",
        "",
    ]
    out += table(
        ["plant", "change", "tests failed", "tests skipped", "verdict"], plant_rows
    )
    probe_rows = []
    for p in r.plants["probe_plants"]:
        base = p["name"].startswith("unplanted")
        ran = p["outcome"] in ("exit 0", "exit 1")
        seen = p["outcome"] != "exit 0" or p["differ"] not in ("0",)
        if not ran:
            verdict = p["outcome"].lower()
        elif base:
            verdict = "baseline" if not seen else "BASELINE FAILS"
        else:
            verdict = "caught" if seen else "not caught"
        probe_rows.append([p["name"], p["change"], p["outcome"], p["differ"], verdict])
    out += [
        "",
        "### T2b. The parity probe's comparison against defects planted in a copy of the probe "
        "(`parity98`, `--fmad=false` build, its own planted sets): how the program ended and "
        "how many of the 20,736 planted special values it counts as differing",
        "",
    ]
    out += table(
        ["plant", "change", "program", "planted special values differing", "verdict"],
        probe_rows,
    )
    return out


def device_tables(r: Records) -> list[str]:
    """T3 to T6: the device measured."""
    first = r.device[DEVICE_SESSIONS[0]]["device"]
    out = [
        "### T3. DRAM copy bandwidth, GB/s: one array of 512 MiB copied to another, the "
        "median of each session (the sessions' median and range)",
        "",
        f"Device: {first['name']}, compute capability {first['capability']}, "
        f"{first['multiprocessors']} multiprocessors, L2 {first['l2_bytes'] / 2**20:g} MiB, "
        f"{first['memory_bus_bits']}-bit bus, memory clock {first['memory_clock_khz'] / 1000:g} MHz; "
        f"runtime {first['runtime']}, driver {first['driver']}; "
        f"{first['repeats']} timed runs after {first['warmups']} warm-ups per measurement.",
        "",
    ]
    out += table(
        ["copy", "GB/s", "per session"],
        [
            [
                label,
                spread([copy_rate(d, key) / 1e9 for d in r.device.values()]),
                ", ".join(g(copy_rate(d, key) / 1e9) for d in r.device.values()),
            ]
            for label, key in (
                ("kernel", "kernel_seconds"),
                ("cudaMemcpy", "memcpy_seconds"),
            )
        ],
    )
    sizes = [row["mib"] for row in r.device[DEVICE_SESSIONS[0]]["l2"]]
    rows = []
    for i, mib in enumerate(sizes):
        reads = [
            d["l2"][i]["bytes_read"] / d["l2"][i]["read_seconds"]["median"]
            for d in r.device.values()
        ]
        copies = [
            d["l2"][i]["copy_bytes_moved"] / d["l2"][i]["copy_seconds"]["median"]
            for d in r.device.values()
        ]
        rows.append(
            [
                str(mib),
                spread([x / 1e9 for x in reads]),
                spread([x / 1e9 for x in copies]),
            ]
        )
    grid = r.device[DEVICE_SESSIONS[0]]["l2_grid"]
    out += [
        "",
        "### T4. Bandwidth by working set, GB/s: read (`__ldcg`, many passes per launch) and a "
        "copy within the set, the sessions' median and range",
        "",
        f"Every thread resident: {grid['read_blocks']} blocks of {grid['threads']} threads.",
        "",
    ]
    out += table(["working set, MiB", "read", "copy within the set"], rows)
    keys = (
        ("FP64 fma, 8 independent chains per thread", "fp64_independent_seconds"),
        ("FP64 fma, one dependent chain", "fp64_dependent_seconds"),
        (
            "FP64 multiply and add as written (--fmad=false)",
            "fp64_multiply_add_unfused_seconds",
        ),
        ("FP32 fma, 8 independent chains", "fp32_independent_seconds"),
        ("FP32 fma, one dependent chain", "fp32_dependent_seconds"),
        (
            "FP64 fma, independent, one warp per multiprocessor",
            "few_fp64_independent_seconds",
        ),
        (
            "FP64 fma, dependent, one warp per multiprocessor",
            "few_fp64_dependent_seconds",
        ),
        (
            "FP32 fma, independent, one warp per multiprocessor",
            "few_fp32_independent_seconds",
        ),
        (
            "FP32 fma, dependent, one warp per multiprocessor",
            "few_fp32_dependent_seconds",
        ),
    )
    rows = [
        [label, spread([flops(d, key) / 1e9 for d in r.device.values()])]
        for label, key in keys
    ]
    ratios = [
        flops(d, "fp32_independent_seconds") / flops(d, "fp64_independent_seconds")
        for d in r.device.values()
    ]
    rows.append(["FP32 over FP64, independent chains", spread(ratios)])
    l2_at = [
        d["l2"][sizes.index(16)]["bytes_read"]
        / d["l2"][sizes.index(16)]["read_seconds"]["median"]
        for d in r.device.values()
    ]
    balance = [
        flops(d, "fp64_independent_seconds") / bw
        for d, bw in zip(r.device.values(), l2_at, strict=True)
    ]
    dram_balance = [
        flops(d, "fp64_independent_seconds") / copy_rate(d, "kernel_seconds")
        for d in r.device.values()
    ]
    rows.append(
        ["FP64 balance against the L2 read at 16 MiB, op/byte", spread(balance)]
    )
    unfused = [
        flops(d, "fp64_multiply_add_unfused_seconds") / bw
        for d, bw in zip(r.device.values(), l2_at, strict=True)
    ]
    rows.append(
        [
            "FP64 balance against the L2 read at 16 MiB, a multiply and an add apart "
            "(prompt 84's count of operations), op/byte",
            spread(unfused),
        ]
    )
    rows.append(["FP64 balance against the DRAM copy, op/byte", spread(dram_balance)])
    out += [
        "",
        "### T5. Floating-point throughput, GFLOP/s (a fused multiply-add counted as two "
        "operations), the sessions' median and range",
        "",
        f"Full occupancy: {r.device[DEVICE_SESSIONS[0]]['flops']['threads']:,.0f} threads; "
        f"one warp per multiprocessor: {r.device[DEVICE_SESSIONS[0]]['flops']['few_threads']:,.0f}.",
        "",
    ]
    out += table(["kernel", "GFLOP/s"], rows)
    rows = []
    for label, key in (
        ("an empty kernel launched back to back", "back_to_back_seconds"),
        ("an empty kernel launched and synchronised", "launch_and_sync_seconds"),
        ("an idle stream's synchronisation", "idle_stream_sync_seconds"),
        ("an empty kernel as one of 100 in a CUDA graph", "graph_kernel_seconds"),
    ):
        rows.append(
            [
                label,
                spread([d["launch"][key]["median"] * 1e6 for d in r.device.values()]),
            ]
        )
    t = r.device[DEVICE_SESSIONS[0]]["transfer"]
    for label, key in (
        ("320x120 field to the device, pageable", "field_h2d_pageable_seconds"),
        ("320x120 field from the device, pageable", "field_d2h_pageable_seconds"),
        ("320x120 field to the device, pinned", "field_h2d_pinned_seconds"),
        ("320x120 field from the device, pinned", "field_d2h_pinned_seconds"),
    ):
        rows.append(
            [
                label,
                spread([d["transfer"][key]["median"] * 1e6 for d in r.device.values()]),
            ]
        )
    out += [
        "",
        "### T6. A launch, a synchronisation and a transfer, microseconds per call (host clock), "
        "the sessions' median and range",
        "",
        f"A 320x120 cell field is {t['field_bytes']:,} bytes. 256 MiB pinned: to the device "
        + spread(
            [
                d["transfer"]["large_bytes"]
                / d["transfer"]["large_h2d_pinned_seconds"]["median"]
                / 1e9
                for d in r.device.values()
            ]
        )
        + " GB/s, from it "
        + spread(
            [
                d["transfer"]["large_bytes"]
                / d["transfer"]["large_d2h_pinned_seconds"]["median"]
                / 1e9
                for d in r.device.values()
            ]
        )
        + " GB/s.",
        "",
    ]
    out += table(["call", "microseconds"], rows)
    return out


# ---------------------------------------------------------------------------
# Parity


def not_in_units(s: dict) -> str:
    """A set's differences that have no size in units, by kind, as a / b / c / d."""
    return (
        f"{s['zero_sign']} / {s['nan_bits']} / {s['non_finite']} / {s['not_in_units']}"
    )


def parity_tables(r: Records) -> list[str]:
    """T7 to T10: parity on the device."""
    builds = ("parity98", "parity98_fused")
    labels = {"parity98": "--fmad=false", "parity98_fused": "--fmad=true"}
    sets = {b: r.parity[b]["sets"] for b in builds}
    faces = {b: [s for s in sets[b] if s["kind"] == "faces"] for b in builds}
    rows = []
    for i, s in enumerate(faces["parity98"]):
        fused = faces["parity98_fused"][i]
        rows.append(
            [
                s["name"].replace("_", " "),
                f"{s['values']:,}",
                f"{s['differ']:,}",
                f"{fused['differ']:,}",
                f"{fused['one_ulp']:,} / {fused['two_ulps']:,} / {fused['more']:,}",
                not_in_units(fused),
                g(fused["largest_ulps"]),
                str(s.get("core_against_reference_differ", "-")),
            ]
        )
    fc = r.faces
    out = [
        "### T7. The limited face values on the device against the CPU core's, bit for bit",
        "",
        "Two values are the same only when their bits are: the sign of a zero and the payload of "
        "a NaN count as differences. A difference has a size in units in the last place only "
        "where the CPU core's value is a normal number; the others are counted under their own "
        "kind.",
        "",
        f"The captured set: the reference's `limited_face_values` on the 320x120 dust release "
        f"run to {fc['t_end']:g} s from its run of record's flow state, the last "
        f"{fc['calls_kept']} of {fc['calls_seen']:,} calls that carry a nonzero upstream value: "
        f"{fc['faces']:,} faces, {fc['faces_nonzero_difference']:,} with a nonzero downstream "
        "difference (the limited branch).",
        "",
    ]
    out += table(
        [
            "set",
            "values",
            f"differ, {labels['parity98']}",
            f"differ, {labels['parity98_fused']}",
            "of those, by 1 unit / 2 / more, --fmad=true",
            "and not in units: sign of a zero / NaN bits / non-finite / zero or "
            "subnormal value, --fmad=true",
            "largest difference in units, --fmad=true",
            "CPU core against the reference's result",
        ],
        rows,
    )
    functions = {b: [s for s in sets[b] if s["kind"] == "function"] for b in builds}
    rows = []
    for i, s in enumerate(functions["parity98"]):
        fused = functions["parity98_fused"][i]
        rows.append(
            [
                s["name"].replace("_", " "),
                s["function"],
                f"{s['values']:,}",
                f"{s['differ']:,}",
                f"{s['one_ulp']:,}",
                f"{s['two_ulps']:,}",
                f"{s['more']:,}",
                not_in_units(s),
                g(s["largest_ulps"]),
                "same"
                if fused["differ"] == s["differ"]
                else f"{fused['differ']:,} differ",
            ]
        )
    cf = r.functions
    out += [
        "",
        "### T8. CUDA's log, pow and exp against the C library's (as the CPU core calls them), on "
        "the arguments the reference hands them",
        "",
        "Prompt 94's captured calls replayed through the reference ("
        + "; ".join(
            f"{name}: {c['log_calls']} log calls, {c['cube_calls']} cube calls"
            for name, c in cf["cases"].items()
        )
        + f"); the stopping rule's in the 80x30 dust release's flow solve from rest "
        f"({cf['stopping_outer']:,} outer iterations).",
        "",
    ]
    out += table(
        [
            "set",
            "function",
            "values",
            "differ",
            "by 1 unit",
            "by 2",
            "by more",
            "not in units: sign of a zero / NaN bits / non-finite / zero or subnormal value",
            "largest, units",
            "--fmad=true build",
        ],
        rows,
    )
    reductions = {b: [s for s in sets[b] if s["kind"] == "reduce"] for b in builds}
    rows = []
    for b in builds:
        planted = [s for s in reductions[b] if s["name"].startswith("planted length")]
        grids = [
            s
            for s in reductions[b]
            if s["name"].startswith("planted ")
            and "x" in s["name"].split()[-1]
            and not s["name"].startswith("planted length")
        ]
        captured = [s for s in reductions[b] if not s["name"].startswith("planted")]
        for label, group in (
            (
                "lengths 1 to 300 under blocks 1, 7, 8, 17, 128, 129 and the length",
                planted,
            ),
            ("the four grids' cell counts by rows", grids),
            ("captured 320x120 fields by rows", captured),
        ):
            rows.append(
                [
                    labels[b],
                    label,
                    f"{len(group):,}",
                    f"{sum(s['dot_same'] for s in group):,}",
                    f"{sum(s['sum_same'] for s in group):,}",
                ]
            )
    out += [
        "",
        "### T9. The fixed-order reductions on the device against the CPU core's "
        "(`reduce::blocked_dot` by rows, `reduce::pairwise_sum`), bit for bit",
        "",
    ]
    out += table(
        [
            "build",
            "arrays",
            "count",
            "blocked dot bit for bit",
            "pairwise sum bit for bit",
        ],
        rows,
    )
    rows = []
    for s in reductions["parity98"]:
        if "seconds" not in s:
            continue
        name = s["name"].replace("_", " ")
        sec, gsec = s["seconds"], s["graph_seconds"]
        same = s["timed_results_same"]
        rel = s["tree_relative"]
        rows.append(
            [
                name,
                f"{s['n']:,}",
                f"{sec['fixed_dot'] * 1e6:.1f} / {gsec['fixed_dot'] * 1e6:.1f}",
                f"{sec['tree_dot'] * 1e6:.1f} / {gsec['tree_dot'] * 1e6:.1f}",
                f"{sec['fixed_sum'] * 1e6:.1f} / {gsec['fixed_sum'] * 1e6:.1f}",
                f"{sec['cub_sum'] * 1e6:.1f} / {gsec['cub_sum'] * 1e6:.1f}",
                f"{'yes' if same['tree_dot'] else 'no'} ({g(rel['tree_dot'], 2)})",
                f"{'yes' if same['cub_sum'] else 'no'} ({g(rel['cub_sum'], 2)})",
            ]
        )
    out += [
        "",
        "### T10. The reductions' cost on the device, microseconds per call: launched on a stream / "
        "inside a CUDA graph (--fmad=false build); whether each tree reduction equals the CPU core's "
        "fixed order (its relative difference)",
        "",
    ]
    out += table(
        [
            "array",
            "terms",
            "fixed-order dot",
            "tree dot (warp shuffles)",
            "fixed-order pairwise sum",
            "CUB DeviceReduce::Sum",
            "tree dot equal",
            "CUB sum equal",
        ],
        rows,
    )
    return out


# ---------------------------------------------------------------------------
# The CPU profile


def timed_runs(r: Records, session: int) -> dict[str, dict]:
    """The first timed run of each grid in a session."""
    out = {}
    for key in sorted(r.profile[session], key=lambda k: int(k.split("_")[0])):
        rec = r.profile[session][key]
        if rec["build"] == "timed" and rec["grid"] not in out:
            out[rec["grid"]] = rec
    return out


def march_costs(r: Records, session: int) -> dict[str, dict]:
    """Per grid: each march stage's seconds per cell and class step, and its share."""
    out = {}
    for grid, rec in timed_runs(r, session).items():
        w = rec["march_window"]
        if w["class_steps"] == 0:
            # The flow solve did not converge, so the run stopped before its march.
            continue
        per = w["class_steps"] * rec["cells"]
        stages = {k: w[k] for k in MARCH_STAGES}
        total = sum(stages.values()) + w["observe"]
        out[grid] = {
            "per_cell": {k: v / per for k, v in stages.items()}
            | {"observe": w["observe"] / (w["steps"] * rec["cells"])},
            "shares": {k: v / total for k, v in stages.items()}
            | {"observe": w["observe"] / total},
            "sweeps_per_class_step": w["sweeps"] / w["class_steps"],
            "implicit_per_cell_sweep": w["implicit"] / (w["sweeps"] * rec["cells"]),
            "window": w,
            "total": total,
        }
    return out


def flow_costs(r: Records, session: int) -> dict[str, dict]:
    """Per grid: each flow stage's seconds per cell and outer iteration."""
    out = {}
    for grid, rec in timed_runs(r, session).items():
        per = rec["outer"] * rec["cells"]
        out[grid] = {
            "per_cell": {k: rec["flow_stages"][k] / per for k in FLOW_STAGES},
            "outer": rec["outer"],
            "cg_per_outer": rec["pressure_iterations"] / rec["outer"],
            "pressure_per_cell_cg": rec["flow_stages"]["pressure"]
            / (rec["pressure_iterations"] * rec["cells"]),
        }
    return out


def profile_tables(r: Records) -> list[str]:
    """T11 to T15: the CPU core by grid."""
    out = []
    for s in PROFILE_SESSIONS:
        costs = march_costs(r, s)
        rows = []
        for grid in GRIDS:
            if grid not in costs:
                rec = timed_runs(r, s)[grid]
                rows.append(
                    [
                        grid,
                        "not run: the flow solve stopped at its cap, exit "
                        f"{rec['exit']}",
                    ]
                    + ["-"] * (len(MARCH_STAGES) + 3)
                )
                continue
            c = costs[grid]
            w = c["window"]
            rows.append(
                [grid, f"{w['class_steps']:,}", g(c["sweeps_per_class_step"])]
                + [
                    f"{c['per_cell'][k] * 1e9:.2f} ({100 * c['shares'][k]:.1f}%)"
                    for k in MARCH_STAGES
                ]
                + [
                    f"{c['per_cell']['observe'] * 1e9:.2f} ({100 * c['shares']['observe']:.1f}%)"
                ]
                + [f"{c['implicit_per_cell_sweep'] * 1e9:.2f}"]
            )
        out += [
            f"### T11.{s}. Session {s}: the march's stages under the timed core, nanoseconds per cell "
            "and class step (observe: per cell and step), from the first march step that starts at "
            "or after the onset (10 s) to 20 s, and each stage's share of the timed seconds",
            "",
        ]
        out += table(
            ["grid", "class steps", "sweeps per class step"]
            + [STAGE_NAMES[k] for k in MARCH_STAGES]
            + [STAGE_NAMES["observe"], "implicit solve per cell and sweep"],
            rows,
        )
        out.append("")
    for s in PROFILE_SESSIONS:
        costs = flow_costs(r, s)
        rows = []
        for grid in GRIDS:
            c = costs[grid]
            rec = timed_runs(r, s)[grid]
            rows.append(
                [
                    grid,
                    f"{c['outer']:,}",
                    "run's exit " + str(rec["exit"]),
                    g(c["cg_per_outer"]),
                ]
                + [f"{c['per_cell'][k] * 1e9:.1f}" for k in FLOW_STAGES]
                + [f"{c['pressure_per_cell_cg'] * 1e9:.2f}"]
            )
        out += [
            f"### T12.{s}. Session {s}: the flow solve's stages from rest (the core's own stage "
            "timers), nanoseconds per cell and outer iteration; a run's exit 1 is a flow solve "
            "stopped at `max_simple_iter` without converging",
            "",
        ]
        out += table(
            [
                "grid",
                "outer iterations",
                "how the run ended",
                "CG iterations per outer",
                *list(FLOW_STAGES),
                "pressure per cell and CG iteration",
            ],
            rows,
        )
        out.append("")
    rows = []
    shared_all = sum(n * b for _, n, b, _ in SHARED)
    shared_read = sum(n * b for _, n, b, read in SHARED if read)
    per_class_all = sum(n * b for _, n, b, _ in PER_CLASS)
    per_class_read = sum(n * b for _, n, b, read in PER_CLASS if read)
    step_read = shared_read + CLASSES * per_class_read
    class_step_read = shared_read + per_class_read
    resident = shared_all + CLASSES * per_class_all
    caches = {
        c["level"]: c["size"]
        for c in r.machine["caches_cpu0"]
        if c["type"] in ("Unified", "Data")
    }
    for grid in GRIDS:
        n = CELLS[grid]
        rows.append(
            [
                grid,
                f"{n:,}",
                f"{class_step_read * n / 2**20:.1f}",
                f"{step_read * n / 2**20:.1f}",
                f"{resident * n / 2**20:.1f}",
            ]
        )
    out += [
        "### T13. The march's working set, MiB, counted from the code (core/include/cfdcore/"
        "transport.hpp, scalar.hpp): what one class step reads, what a step of five classes reads, "
        "and every resident array of the transport solver",
        "",
        f"Per cell: a class step reads {class_step_read} bytes ({shared_read} shared, "
        f"{per_class_read} of its class); a step of {CLASSES} classes {step_read}; resident "
        f"{resident}. The caches of cpu0: "
        + ", ".join(f"L{k} {v}" for k, v in sorted(caches.items()))
        + ".",
        "",
    ]
    out += table(
        ["grid", "cells", "one class step reads", "one step reads", "resident"], rows
    )
    out.append("")
    out += table(
        ["array (per cell)", "values", "bytes each", "read by a class step", "kind"],
        [
            [w, str(n), str(b), "yes" if read else "no", "per class"]
            for w, n, b, read in PER_CLASS
        ]
        + [
            [w, str(n), str(b), "yes" if read else "no", "shared"]
            for w, n, b, read in SHARED
        ],
    )
    rows = []
    for s in PROFILE_SESSIONS:
        runs = r.profile[s]
        for grid in ("80x30", "160x60"):
            pair = [
                rec
                for key, rec in sorted(
                    runs.items(), key=lambda kv: int(kv[0].split("_")[0])
                )
                if rec["grid"] == grid
            ]
            plain = [p for p in pair if p["build"] == "plain"]
            timed = [p for p in pair if p["build"] == "timed"]
            rows.append(
                [
                    str(s),
                    grid,
                    ", ".join(f"{p['march_seconds']:.2f}" for p in plain),
                    ", ".join(f"{p['march_seconds']:.2f}" for p in timed),
                    ", ".join(f"{p['flow_seconds']:.2f}" for p in plain),
                    ", ".join(f"{p['flow_seconds']:.2f}" for p in timed),
                    ", ".join(str(p["outer"]) for p in pair),
                ]
            )
    out += [
        "",
        "### T14. The timers' cost: the whole march and the flow solve, seconds, under the plain "
        "core and the timed core (the timed runs in the order run), and the outer counts",
        "",
    ]
    out += table(
        [
            "session",
            "grid",
            "march, plain",
            "march, timed",
            "flow, plain",
            "flow, timed",
            "outer counts",
        ],
        rows,
    )
    rows = []
    for s in PROFILE_SESSIONS:
        st = r.profile_state[s]
        rows.append(
            [
                str(s),
                st["started"],
                "; ".join(st["before"]["windows"]),
                "; ".join(st["after"]["windows"]),
            ]
        )
    for s, d in r.device.items():
        st = d["session"]
        rows.append(
            [
                f"device {s}",
                st["before"]["time"],
                "; ".join(st["before"]["windows"] + st["before"]["gpu"]),
                "; ".join(st["after"]["windows"] + st["after"]["gpu"]),
            ]
        )
    out += [
        "",
        "### T15. The machine's state before and after each session (Windows' busiest processes, "
        "percent of one logical processor; power; the processor's performance; model servers; "
        "Java processes; the device's state)",
        "",
    ]
    out += table(["session", "started", "before", "after"], rows)
    return out


def tables(r: Records) -> str:
    """Every table, with the head naming the commits."""
    commits = r.commits()
    names = sorted(commits, key=lambda c: -len(commits[c]))
    diff = differing(names)
    if diff:
        raise SystemExit(f"the records' commits differ in what computed them: {diff}")
    head = [
        "# Prompt 98: the tables",
        "",
        "Generated by `docs/reports/probe98/tables98.py` from the records in `results/builder98/`; "
        "`--check` regenerates and compares. The records name "
        + ", ".join(f"{c} ({len(v)})" for c, v in commits.items())
        + (
            "; no file they were computed by differs between those commits."
            if len(commits) > 1
            else "."
        ),
        "",
    ]
    body = [
        *predictions(r),
        "",
        *toolchain(r),
        "",
        *device_tables(r),
        "",
        *parity_tables(r),
        "",
        *profile_tables(r),
    ]
    return "\n".join(head + body) + "\n"


def main() -> None:
    """Write tables98.md, or check it."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    a = parser.parse_args()
    text = tables(Records())
    if a.check:
        same = TABLES.read_text(encoding="utf-8").replace("\r\n", "\n") == text
        print(
            "tables98.md matches the records"
            if same
            else "tables98.md DIFFERS from the records"
        )
        sys.exit(0 if same else 1)
    TABLES.write_text(text, encoding="utf-8")
    print(f"wrote {TABLES}")


if __name__ == "__main__":
    main()
