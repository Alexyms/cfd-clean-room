"""The tables of docs/reports/sysml_pilot.md, generated from this folder's records.

    python docs/reports/sysml111/tables111.py           # write tables111.md
    python docs/reports/sysml111/tables111.py --check   # exit 1 if it is stale

The records are the socket recorder's (tools/sysml/netwatch.py), one JSON file
per recorded run, the names of the hosts the setup reached (setup_hosts.json)
and the plants' (plants111.json). The report's prose points at these tables
and restates none of their numbers.
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "tables111.md"

RUNS = (
    ("net_setup.json", "setup, from nothing"),
    ("net_setup_again.json", "setup, run again"),
    ("net_all.json", "`sysml_tool.py all`"),
    ("net_all_no_network.json", "`sysml_tool.py all`, no network"),
    ("net_control_no_network.json", "control: curl to a host name, no network"),
    ("net_control_address_no_network.json", "control: curl to an address, no network"),
)


def load(name: str) -> dict:
    """One record of this folder."""
    return json.loads((HERE / name).read_text(encoding="utf-8"))


def host_of(endpoint: str) -> str:
    """The address of an ``address:port`` as ss prints it."""
    return endpoint.rpartition(":")[0].strip("[]").split("%", 1)[0]


def process_names(process: str) -> str:
    """The program names of ss's process column, or a dash."""
    names = sorted(
        {part.split('"')[1] for part in process.split("(") if part.startswith('"')}
    )
    return ", ".join(names) or "-"


def runs_table() -> list[str]:
    """T1: each recorded run and how it was sampled."""
    lines = [
        "## T1. The recorded runs\n\n",
        "| Run | Exit | Wall (s) | Samples | Longest interval (s) | Intervals over 0.1 s | "
        "Sockets seen | Held by the command | Peers that are not 127.0.0.1 or ::1 |\n",
        "|---|---|---|---|---|---|---|---|---|\n",
    ]
    for name, label in RUNS:
        record = load(name)
        mine = [s for s in record["sockets"] if s["of_the_command"]]
        lines.append(
            f"| {label} | {record['exit_code']} | {record['wall_s']:.1f} | {record['samples']} | "
            f"{record['longest_interval_s']:.3f} | {record['intervals_over_100ms']} | "
            f"{len(record['sockets'])} | {len(mine)} | {len(record['other_peers'])} |\n"
        )
    return lines


def command_sockets(name: str, title: str) -> list[str]:
    """Every socket a run's own processes held, grouped by program and peer."""
    record = load(name)
    groups: dict[tuple[str, str, str, str, str], int] = defaultdict(int)
    for sock in record["sockets"]:
        if not sock["of_the_command"]:
            continue
        key = (
            process_names(sock["process"]),
            sock["netid"],
            sock["peer_class"],
            host_of(sock["local"]),
            host_of(sock["peer"]),
        )
        groups[key] += 1
    lines = [
        f"## {title}\n\n",
        "| Program | Protocol | Peer is | Local address | Peer address | Distinct sockets |\n",
        "|---|---|---|---|---|---|\n",
    ]
    for (program, netid, kind, local, peer), count in sorted(groups.items()):
        lines.append(f"| {program} | {netid} | {kind} | {local} | {peer} | {count} |\n")
    if not groups:
        lines.append("| (none) | | | | | 0 |\n")
    return lines


def other_sockets(name: str, title: str) -> list[str]:
    """Every socket with a peer that is not local, whoever held it."""
    record = load(name)
    hosts = json.loads((HERE / "setup_hosts.json").read_text(encoding="utf-8"))
    names = {
        address: host for host, addresses in hosts.items() for address in addresses
    }
    groups: dict[tuple[str, str, str, bool], list[float]] = defaultdict(list)
    for sock in record["sockets"]:
        if sock["peer_class"] != "other":
            continue
        key = (
            sock["netid"],
            sock["peer"],
            process_names(sock["process"]),
            sock["in_baseline"],
        )
        groups[key] += [sock["first_seen_s"], sock["last_seen_s"]]
    lines = [
        f"## {title}\n\n",
        "| Protocol | Peer | Host | Program | Held before the run | First seen (s) | Last seen (s) |\n",
        "|---|---|---|---|---|---|---|\n",
    ]
    for (netid, peer, program, baseline), times in sorted(groups.items()):
        host = names.get(host_of(peer), "not named")
        lines.append(
            f"| {netid} | {peer} | {host} | {program} | {'yes' if baseline else 'no'} | "
            f"{min(times):.2f} | {max(times):.2f} |\n"
        )
    if not groups:
        lines.append("| (none) | | | | | | |\n")
    return lines


def plants_table() -> list[str]:
    """T6: the plants against the tests that read committed files."""
    rows = load("plants111.json")
    lines = [
        "## T6. Plants against the tests that read committed files\n\n",
        "| Test file | Plant | Result | Failing test |\n|---|---|---|---|\n",
    ]
    for row in rows:
        lines.append(
            f"| `{row['file']}` | {row['plant']} | {row['result']} | `{row['failing']}` |\n"
        )
    caught = sum(row["result"].startswith("caught") for row in rows)
    lines.append(f"\n{caught} of {len(rows)} caught.\n")
    return lines


def suite_table() -> list[str]:
    """T7: the suite's counts, and the named tests' outcomes in the Windows run."""
    record = load("suite_counts.json")
    lines = [
        "## T7. The suite before and after, and the tests the model names\n\n",
        "| Platform | When | Collected | Passed | Failed | Skipped |\n|---|---|---|---|---|---|\n",
    ]
    for key, when in (
        ("windows_before", "at the base commit"),
        ("windows_after", "on the branch"),
    ):
        counts = record[key]
        lines.append(
            f"| Windows, the suite run | {when} | {counts['collected']} | {counts['passed']} | "
            f"{counts['failed']} | {counts['skipped']} |\n"
        )
    lines.append(
        f"| WSL2, collected only | at the base commit | {record['wsl_collected_before']} | | | |\n"
    )
    lines.append(
        f"| WSL2, collected only | on the branch | {record['wsl_collected_after']} | | | |\n"
    )
    outcomes = record["named_results"]
    lines.append(
        "\nThe verification cases' tests in the Windows run on the branch (model hash "
        f"`{record['model_hash']}`), read by `sysml_tool.py`'s own reader:\n\n"
        "| Tests named | Named and absent from the run | Results passed | Results failed | "
        "Results skipped | Findings of the reconciliation with the run |\n|---|---|---|---|---|---|\n"
        f"| {record['tests_named']} | {record['named_absent_from_the_run']} | {outcomes['passed']} | "
        f"{outcomes['failed']} | {outcomes['skipped']} | "
        f"{len(record['reconcile_findings_with_the_run'])} |\n"
    )
    lines.append(
        "\nA named test may be a class or a file, so the results outnumber the names. The WSL2 "
        "suite was collected and not run: its device tests would use the GPU.\n"
    )
    return lines


def render() -> str:
    """The whole tables file."""
    parts = [
        "<!-- GENERATED by docs/reports/sysml111/tables111.py from this folder's records. "
        "Do not edit by hand. -->\n",
        "# Tables of the SysML pilot's report (prompt 111)\n\n",
        "A socket is counted once per distinct protocol, state, local address, peer and process. "
        "A peer is `local` when it is 127.0.0.1 or ::1, `none` for a listening or unconnected "
        "socket, and `other` for anything else (tools/sysml/netwatch.py).\n\n",
    ]
    parts += runs_table()
    parts.append("\n")
    parts += command_sockets(
        "net_all.json", "T2. Sockets the tool's own processes held during `all`"
    )
    parts.append("\n")
    parts += other_sockets(
        "net_all.json", "T3. Every socket with a peer that is not local, during `all`"
    )
    parts.append("\n")
    parts += other_sockets(
        "net_setup.json",
        "T4. Every socket with a peer that is not local, during the setup",
    )
    parts.append("\n")
    parts += command_sockets(
        "net_all_no_network.json",
        "T5. Sockets of the machine's own namespace held by the tool, run with no network",
    )
    parts.append("\n")
    parts += plants_table()
    parts.append("\n")
    parts += suite_table()
    return "".join(parts)


def main() -> int:
    """Write the tables, or with ``--check`` compare them."""
    text = render()
    if "--check" in sys.argv[1:]:
        current = OUTPUT.read_text(encoding="utf-8") if OUTPUT.exists() else ""
        if current != text:
            print("tables111.md is stale", file=sys.stderr)
            return 1
        print("tables111.md is current")
        return 0
    OUTPUT.write_text(text, encoding="utf-8", newline="\n")
    print(f"wrote {OUTPUT.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
