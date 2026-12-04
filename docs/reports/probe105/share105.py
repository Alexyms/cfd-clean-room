"""Prompt 105b's measure of test S6: processes sharing the device, and the driver's events.

    python docs/reports/probe105/share105.py run --tag TAG --tree DIR --build DIR
        [--n 3] [--reps 3] [--min-seconds 300] -- COMMAND ...
    python docs/reports/probe105/share105.py events --start ISO --end ISO

Run under WSL2. ``run`` starts ``--n`` processes at once, each repeating COMMAND
(argv; ``{py}`` is the Linux environment's interpreter and ``{build}`` and
``{tree}`` the directories given) in ``--tree`` with ``_cfdcore`` from ``--build``
until ``--min-seconds`` have passed, and does that ``--reps`` times. Before each
repetition it lists the processes on the device (``nvidia-smi.exe``, which sees
Windows' processes as well as WSL's); after it, it reads from the Windows System
log the ``nvlddmkm`` events between the repetition's start and end, both taken
from Windows' own clock (read only, through ``powershell.exe``), and counts in
the processes' output CUDA's error 719 and ``unspecified launch failure``.
Each repetition is one line of ``results/builder105b/share.jsonl``; each
process's output is kept under ``results/builder105b/share/``.
"""

import argparse
import json
import os
import re
import subprocess
import time
from pathlib import Path

REPO = Path("/mnt/c/Users/tomat/Projects/cfd_clean_room")
OUT = REPO / "results" / "builder105b"
PY = str(Path.home() / ".venvs" / "cfd_clean_room" / "bin" / "python")
DEVICE_ERROR = re.compile(r"\b719\b|unspecified launch failure")


def powershell(script: str) -> str:
    """Run a PowerShell script on the Windows side and return its output."""
    done = subprocess.run(
        ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", script],
        capture_output=True,
        text=True,
        check=True,
    )
    return done.stdout.replace("\r", "")


def windows_now() -> str:
    """Windows' clock, ISO 8601 with its offset."""
    return powershell("(Get-Date).ToString('o')").strip()


def events(start: str, end: str) -> dict[str, int]:
    """The nvlddmkm events of the System log between two Windows times, by id."""
    script = (
        f"$s=[datetime]::Parse('{start}'); $e=[datetime]::Parse('{end}'); "
        "$x=@(Get-WinEvent -FilterHashtable @{LogName='System'; ProviderName='nvlddmkm'; "
        "StartTime=$s; EndTime=$e} -ErrorAction SilentlyContinue); "
        '$x | Group-Object Id | ForEach-Object { "$($_.Name) $($_.Count)" }'
    )
    counts: dict[str, int] = {}
    for line in powershell(script).splitlines():
        parts = line.split()
        if len(parts) == 2:
            counts[parts[0]] = int(parts[1])
    return counts


def device_users() -> list[str]:
    """The compute processes on the device, as nvidia-smi.exe lists them."""
    done = subprocess.run(
        [
            "nvidia-smi.exe",
            "--query-compute-apps=pid,process_name,used_memory",
            "--format=csv,noheader",
        ],
        capture_output=True,
        text=True,
    )
    return [
        line.strip()
        for line in done.stdout.replace("\r", "").splitlines()
        if line.strip()
    ]


def run(args: argparse.Namespace) -> None:
    """Run the condition's repetitions and record each."""
    tree = str(Path(args.tree).expanduser())
    build = str(Path(args.build).expanduser())
    command = [c.format(py=PY, build=build, tree=tree) for c in args.command]
    env = dict(os.environ)
    env.update(
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        NPY_DISABLE_CPU_FEATURES="X86_V4",
        CFD_CORE_REQUIRED="1",
        CFD_REQUIRE_CUDA="1",
        PYTHONPATH=f"{build}:{tree}",
    )
    logs = OUT / "share"
    logs.mkdir(parents=True, exist_ok=True)
    for rep in range(args.reps):
        users = device_users()
        start = windows_now()
        t0 = time.monotonic()
        loop = (
            f"end=$((SECONDS+{args.min_seconds})); i=0; "
            'while :; do i=$((i+1)); echo "=== run $i exit-follows"; "$@"; '
            'echo "=== exit $?"; [ $SECONDS -ge $end ] && break; done'
        )
        paths = [logs / f"{args.tag}_r{rep}_p{k}.log" for k in range(args.n)]
        procs = []
        for path in paths:
            handle = path.open("w")
            procs.append(
                (
                    subprocess.Popen(
                        ["bash", "-c", loop, "loop", *command],
                        cwd=tree,
                        env=env,
                        stdout=handle,
                        stderr=subprocess.STDOUT,
                    ),
                    handle,
                )
            )
        for proc, handle in procs:
            proc.wait()
            handle.close()
        seconds = time.monotonic() - t0
        end = windows_now()
        processes = []
        for path in paths:
            text = path.read_text(errors="replace")
            exits = [int(x) for x in re.findall(r"^=== exit (\d+)$", text, re.M)]
            summaries = [
                line.strip("= ")
                for line in text.splitlines()
                if re.search(
                    r"\d+ passed|\d+ failed|\d+ error|tests? ran|PASSED|FAILED  \]",
                    line,
                )
            ]
            processes.append(
                {
                    "log": str(path.relative_to(REPO)),
                    "runs": len(exits),
                    "exits": exits,
                    "device_errors": len(DEVICE_ERROR.findall(text)),
                    "summaries": summaries[-4 * max(1, len(exits)) :],
                }
            )
        counts = events(start, end)
        record = {
            "tag": args.tag,
            "rep": rep,
            "n": args.n,
            "command": args.command,
            "tree": tree,
            "start": start,
            "end": end,
            "seconds": round(seconds, 1),
            "device_users_before": users,
            "events": counts,
            "event13": counts.get("13", 0),
            "event153": counts.get("153", 0),
            "device_errors": sum(p["device_errors"] for p in processes),
            "all_passed": all(e == 0 for p in processes for e in p["exits"]),
            "processes": processes,
        }
        with (OUT / "share.jsonl").open("a") as f:
            f.write(json.dumps(record) + "\n")
        print(
            f"{args.tag} rep {rep}: {seconds:.0f} s, event 13 {record['event13']}, "
            f"153 {record['event153']}, device errors {record['device_errors']}, "
            f"runs {[p['runs'] for p in processes]}, all passed {record['all_passed']}",
            flush=True,
        )


def main() -> None:
    """Parse the command line and run the subcommand."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="what", required=True)
    r = sub.add_parser("run")
    r.add_argument("--tag", required=True)
    r.add_argument("--tree", required=True)
    r.add_argument("--build", required=True)
    r.add_argument("--n", type=int, default=3)
    r.add_argument("--reps", type=int, default=3)
    r.add_argument("--min-seconds", type=int, default=300)
    r.add_argument("command", nargs="+")
    e = sub.add_parser("events")
    e.add_argument("--start", required=True)
    e.add_argument("--end", required=True)
    args = parser.parse_args()
    if args.what == "run":
        run(args)
    else:
        print(json.dumps(events(args.start, args.end)))


if __name__ == "__main__":
    main()
