#!/usr/bin/env python3
"""Record every TCP and UDP socket the machine holds while a command runs.

The SysML toolchain is local and offline by decision (ADR-019 C), and whether
anything leaves the machine is measured, not assumed (prompt 111, item 11).
This runs a command and, until it ends, lists the sockets with ``ss -tunapH``
at a fixed period, keeping each distinct socket once with when it was first
and last seen and whether a process of the command's own tree held it.

    python3 tools/sysml/netwatch.py --out record.json -- COMMAND [ARG ...]

Linux only, standard library only, no root: a socket ``ss`` cannot attribute to
a process without root is still listed, with no process. A remote address is
the peer of a socket that has one; a listening or unconnected socket has none.
A peer is ``local`` when it is 127.0.0.1 or ::1 (or the IPv4-mapped form of
127.0.0.1, which a dual-stack socket reports) and ``other`` for anything else,
another 127.x address included, since a query to a local resolver stub is a
lookup that leaves the machine.

The sampler cannot see a connection that opens and closes between two samples.
The record states the longest interval between samples so a reader can judge
that, and ``--no-network`` gives the measurement with no such gap: the command
then runs in a network namespace of its own that holds a loopback interface
and nothing else, so nothing it does can reach another machine, and a command
that needs to would fail.
"""

from __future__ import annotations

import argparse
import ipaddress
import json
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

LOCAL_PEERS = frozenset({"127.0.0.1", "::1"})
WILDCARD_HOSTS = frozenset({"*", "0.0.0.0", "::"})
DEFAULT_PERIOD_S = 0.05
REQUIRED_PERIOD_S = 0.1


@dataclass(frozen=True)
class Socket:
    """One row of ``ss -tunapH``."""

    netid: str
    state: str
    local: str
    peer: str
    process: str
    pids: tuple[int, ...]


def split_endpoint(endpoint: str) -> tuple[str, str]:
    """Split ``address:port`` at its last colon; brackets and a scope are dropped.

    Parameters
    ----------
    endpoint : str
        An address and port as ``ss`` prints them, for example
        ``127.0.0.53%lo:53``, ``[::ffff:127.0.0.1]:40123`` or ``*:*``.

    Returns
    -------
    tuple[str, str]
        The host and the port, both as text.
    """
    host, _, port = endpoint.rpartition(":")
    host = host.strip("[]")
    host = host.split("%", 1)[0]
    return host, port


def classify_peer(peer: str) -> str:
    """Say what a socket's peer is: ``none``, ``local`` or ``other``.

    Parameters
    ----------
    peer : str
        The peer column of ``ss``.

    Returns
    -------
    str
        ``none`` for a wildcard (a listening or unconnected socket), ``local``
        for 127.0.0.1, ::1 and the IPv4-mapped 127.0.0.1, ``other`` for every
        other address, and for text that does not parse as an address.
    """
    host, _ = split_endpoint(peer)
    if host in WILDCARD_HOSTS:
        return "none"
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return "other"
    if isinstance(address, ipaddress.IPv6Address) and address.ipv4_mapped is not None:
        address = address.ipv4_mapped
    return "local" if str(address) in LOCAL_PEERS else "other"


def parse_ss(text: str) -> list[Socket]:
    """Parse the output of ``ss -tunapH`` into sockets.

    Parameters
    ----------
    text : str
        The command's standard output, one socket a line, no header.

    Returns
    -------
    list[Socket]
        One entry per line that has the six leading columns. The process
        column is kept as text and its ``pid=`` numbers are read out of it.
    """
    sockets = []
    for line in text.splitlines():
        fields = line.split()
        if len(fields) < 6:
            continue
        process = " ".join(fields[6:])
        pids = tuple(
            int(part[4:].rstrip(",)"))
            for part in process.replace(",", " ").split()
            if part.startswith("pid=") and part[4:].rstrip(",)").isdigit()
        )
        sockets.append(
            Socket(
                netid=fields[0],
                state=fields[1],
                local=fields[4],
                peer=fields[5],
                process=process,
                pids=pids,
            )
        )
    return sockets


def descendants(root_pid: int) -> set[int]:
    """The process ``root_pid`` and every process below it, read from /proc."""
    parents: dict[int, int] = {}
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            stat = (entry / "stat").read_text()
        except OSError:
            continue
        # The command name sits in parentheses and may hold spaces; the parent
        # is the second field after the closing one.
        tail = stat.rsplit(")", 1)[-1].split()
        if len(tail) >= 2 and tail[1].isdigit():
            parents[int(entry.name)] = int(tail[1])
    tree = {root_pid}
    grew = True
    while grew:
        grew = False
        for pid, parent in parents.items():
            if parent in tree and pid not in tree:
                tree.add(pid)
                grew = True
    return tree


def watch(command: list[str], period_s: float) -> dict[str, object]:
    """Run ``command`` and record the sockets held until it ends.

    Parameters
    ----------
    command : list[str]
        The command and its arguments.
    period_s : float
        The time between two samples' starts, in seconds.

    Returns
    -------
    dict[str, object]
        The record: the command, its exit code, the sampling statistics, the
        sockets held before it started (``baseline``) and every distinct
        socket seen while it ran (``sockets``), each with its peer's class.
    """
    listing = ["ss", "-tunapH"]
    before = parse_ss(subprocess.run(listing, capture_output=True, text=True).stdout)
    baseline = {(s.netid, s.state, s.local, s.peer, s.process) for s in before}

    seen: dict[tuple[str, str, str, str, str], dict[str, object]] = {}
    started = time.monotonic()
    child = subprocess.Popen(command)
    samples = 0
    longest = 0.0
    late = 0
    last_start: float | None = None
    ever_in_tree: set[int] = set()
    while True:
        sample_start = time.monotonic()
        if last_start is not None:
            interval = sample_start - last_start
            longest = max(longest, interval)
            late += interval > REQUIRED_PERIOD_S
        last_start = sample_start
        running = child.poll() is None
        ever_in_tree |= descendants(child.pid)
        output = subprocess.run(listing, capture_output=True, text=True).stdout
        samples += 1
        now = time.monotonic() - started
        for sock in parse_ss(output):
            key = (sock.netid, sock.state, sock.local, sock.peer, sock.process)
            entry = seen.get(key)
            if entry is None:
                entry = {
                    "netid": sock.netid,
                    "state": sock.state,
                    "local": sock.local,
                    "peer": sock.peer,
                    "peer_class": classify_peer(sock.peer),
                    "process": sock.process,
                    "of_the_command": False,
                    "in_baseline": key in baseline,
                    "first_seen_s": round(now, 3),
                    "samples": 0,
                }
                seen[key] = entry
            entry["last_seen_s"] = round(now, 3)
            entry["samples"] = int(entry["samples"]) + 1
            if any(pid in ever_in_tree for pid in sock.pids):
                entry["of_the_command"] = True
        if not running:
            break
        remaining = period_s - (time.monotonic() - sample_start)
        if remaining > 0:
            time.sleep(remaining)

    sockets = sorted(
        seen.values(), key=lambda e: (e["first_seen_s"], e["netid"], e["local"])
    )
    return {
        "command": command,
        "exit_code": child.returncode,
        "wall_s": round(time.monotonic() - started, 3),
        "period_s": period_s,
        "samples": samples,
        "longest_interval_s": round(longest, 4),
        "intervals_over_100ms": late,
        "baseline": [
            {
                "netid": s.netid,
                "state": s.state,
                "local": s.local,
                "peer": s.peer,
                "peer_class": classify_peer(s.peer),
                "process": s.process,
            }
            for s in before
        ],
        "sockets": sockets,
        "other_peers": sorted(
            {str(e["peer"]) for e in sockets if e["peer_class"] == "other"}
        ),
    }


def no_network_command(command: list[str]) -> list[str]:
    """Wrap ``command`` to run in a network namespace holding only loopback.

    ``unshare -r -n`` makes a user and a network namespace for the one process
    tree, with no root and no change to the machine's own networking; the new
    namespace's loopback interface is brought up and nothing else exists in it.
    """
    if shutil.which("unshare") is None or shutil.which("ip") is None:
        raise SystemExit("netwatch: --no-network needs unshare and ip.")
    script = 'ip link set lo up && exec "$@"'
    return ["unshare", "-r", "-n", "bash", "-c", script, "netwatch", *command]


def main(argv: list[str] | None = None) -> int:
    """Run the command under the recorder and write the record."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True, help="the JSON record")
    parser.add_argument("--period", type=float, default=DEFAULT_PERIOD_S)
    parser.add_argument(
        "--no-network",
        action="store_true",
        help="run the command in a network namespace with loopback only",
    )
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        parser.error("no command given")
    if not sys.platform.startswith("linux") or shutil.which("ss") is None:
        raise SystemExit("netwatch: needs Linux and ss (iproute2).")
    if args.no_network:
        command = no_network_command(command)
    record = watch(command, args.period)
    record["no_network_namespace"] = bool(args.no_network)
    args.out.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    print(
        f"netwatch: exit {record['exit_code']}, {record['samples']} samples, "
        f"longest interval {record['longest_interval_s']} s, "
        f"{len(record['sockets'])} sockets, other peers: "
        f"{', '.join(record['other_peers']) or 'none'}"
    )
    return int(record["exit_code"])


if __name__ == "__main__":
    raise SystemExit(main())
