"""A run in a tree's own code, stopped as prompt 102's and 105's restarts stop it.

    python stopped107.py <tree> march <scenario> <run file> <step>
    python stopped107.py <tree> steady <scenario> <run file> <step>

Prompt 107's probe runs each restart from the tree it measures ("before", a
worktree of origin/main, or "after", the branch), so the stopped run imports
that tree's ``src``, not the probe's. ``march``: the run raises from ``on_step``
after STEP (prompt 102's restart). ``steady``: the run raises once its first
steady checkpoint is written (prompt 105's). The last line printed says where
it stopped. Run with the tree's ``_cfdcore`` on PYTHONPATH (``probe107.tree_env``).
"""

import sys
from pathlib import Path


class StopError(RuntimeError):
    """The crash the restart continues from."""


def main(argv: list[str]) -> int:
    """Run the scenario in the tree's code and stop it; 0 when it stopped as asked."""
    tree, mode, scenario, out, step = argv
    sys.path.insert(0, str(Path(tree)))
    from src.config import SimConfig
    from src.io_manager import RunFile
    from src.time_integration import Provenance, run

    config = SimConfig(scenario)
    provenance = Provenance.here("probe107-stopped")
    try:
        if mode == "march":

            def stop(record: object) -> None:
                if record.step == int(step):  # type: ignore[attr-defined]
                    raise StopError(f"stopped after step {step}")

            run(config, out, on_step=stop, provenance=provenance)
        else:
            original = RunFile.write_steady_checkpoint

            def stop_after(self: RunFile, checkpoint: object, fingerprint: str) -> None:
                original(self, checkpoint, fingerprint)
                outer = checkpoint.state.outer  # type: ignore[attr-defined]
                raise StopError(f"stopped at the steady checkpoint {outer}")

            RunFile.write_steady_checkpoint = stop_after  # type: ignore[method-assign]
            run(config, out, provenance=provenance)
    except StopError as stopped:
        print(stopped)
        return 0
    print("the run was not stopped")
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
