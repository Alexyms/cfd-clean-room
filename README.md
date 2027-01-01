# CFD Clean Room

A simulation of the air and the dust in a semiconductor clean room, and the decisions it supports. It answers four questions about a room:

1. Where should the particle sensors go?
2. When a sensor reads high, where did the dust come from?
3. How long until the room is clean again?
4. What does a failure, such as a blocked floor return, change?

![Dust released on top of the lithography tool, 25 seconds into the run](docs/images/dust_release.png)

*Dust released on the lithography tool, seen from the side. Clean air enters through the ceiling and leaves through the floor. The four sensors first configured for the room (circles) never light. One of the four the tool chose (squares) lights 4.04 s after the release began. [How the picture was made](docs/reports/phase7_site_assets.md).*

## What it found

Coverage is the share of simulated small dust releases that at least one sensor of a layout detects. The first three results are for the room with two machines' own vents off, the server rack's fan and the etch chamber's exhaust (422 release spots). The last two start from the room as designed, with those vents running (407 release spots; the room after the two failures has five more).

- **Four sensors placed by the tool detect 45.7% of releases, against 20.4% for the four first configured.** Measured on 422 release spots, scored on releases kept out of the choice. The layout is for this room: choose it from one half of the room and it sees almost nothing in the other. [Record](docs/reports/probe122/tables122.md)
- **One reading narrows the source to a region, not a spot.** For a detected release, half the time 59 or more of the 422 spots fit the reading, spread over about 3 m. Every detection came from one sensor alone, so there was no second reading to compare. [Record](docs/reports/probe122/tables122.md)
- **After a 30 s release, the room is clean again within 42.7 s of its start for half the spots, and within 224.4 s for nine in ten.** For 16 of the 422 the run did not show it clean within 600 s. [Record](docs/reports/probe122/tables122.md)
- **Two failures can still the air in an aisle.** With one stretch of ceiling filters missing and two floor returns blocked, the air near the floor beside the lithography tool falls from 0.75 m/s to almost nothing, and the spots not shown clean rise from 16 of 407 to 93 of 412. [Record](docs/reports/failed_room.md)
- **One layout can be chosen for failures planned in advance.** On releases kept out of the choice, four sensors chosen over twelve states of the room detect 59.2% after those two failures, against 41.8% for four chosen for normal running. In normal running the two are about level, 41.6% and 40.8%. It promises nothing about failures left off the list, and two states had no answer because their air never settled. [The shares](docs/reports/bench_fix.md), [the method](docs/reports/planned_failures.md)

## What it does not do

- It is a 2D slice of the room, so real plumes will differ.
- The air is at one temperature. Heat is left out.
- The flow and the dust transport are checked against published experiments and exact solutions. The dust results have never been compared with a real clean room.
- It needs air that settles to a steady flow. Where the flow keeps changing it gives no answer.

## How it is built and checked

- **The solver** is written from scratch: finite volumes, a k-epsilon turbulence model, and five particle sizes from 0.1 to 5 micrometres with settling and deposition. There are three implementations of it. The NumPy one is the reference, the C++ one must match it, and the CUDA one must match the C++ one. [Phase 6 report](docs/reports/phase6_gate_report.md)
- **Validation** runs against published cases, among them the lid-driven cavity, the backward-facing step, the impinging jet and the Annex 20 room. Results outside their criterion are recorded so. [Validation cases](System-model/generated/RTM.md)
- **A system model** in SysML v2 holds the requirements and links each to the code and the test that verifies it. A check in CI fails when they disagree. [Requirements](System-model/generated/REQUIREMENTS.md)
- **Predictions come first.** In the later phases the expected numbers are committed before a run, then scored, misses included.
- **It was built using Claude.** One session builds a change, a second reviews it and a third tests it, each without the builder's context. I set the goals, approve every requirement and physics choice, and decide every merge. [The working rules](docs/CHARTER.md)

## Setup

You need Git and Python 3.12 or later. This is all the reference solver and the tests need.

Windows, in PowerShell:

```powershell
git clone https://github.com/Alexyms/cfd-clean-room.git
cd cfd-clean-room
python -m venv .venv
.venv\Scripts\Activate.ps1
```

Linux or WSL2 (Ubuntu also needs the `python3-venv` package):

```bash
git clone https://github.com/Alexyms/cfd-clean-room.git
cd cfd-clean-room
python3 -m venv .venv
source .venv/bin/activate
```

If PowerShell refuses the activation script, run `Set-ExecutionPolicy -Scope Process RemoteSigned` first. Then on either:

```
python -m pip install -r requirements.txt -r requirements-dev.txt
python -m pytest tests/test_poiseuille.py -v
python scripts/view_field.py val002_20x20
```

The test solves channel flow and compares it with the exact answer; it takes one to four minutes. The last line solves the lid-driven cavity and writes a picture of the flow and its comparison with published values into `results/`.

The compiled C++ core and the CUDA device are optional and make long runs practical. They build under Linux or WSL2 with a C++20 compiler, CMake and Ninja, by `scripts/build_core.sh`, whose header explains the options. Tests that need them skip without them.

## Where to read next

- [Where the project stands](docs/STATUS.md)
- [The sensor and failure decisions](docs/reports/planned_failures.md), and [the Phase 7 report](docs/reports/phase7_gate_report.md) with what went wrong along the way
- [Why each design choice was made](docs/ADR/INDEX.md)
- [The plan](docs/PROJECT_PLAN.md), with 3D next

## License

MIT. See [LICENSE](LICENSE).
