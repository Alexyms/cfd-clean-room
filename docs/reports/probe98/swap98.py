"""Replace one text in a file, found exactly once (plants98.sh's planter).

    python swap98.py FILE OLD NEW [FILE OLD NEW ...]

Exits 1, changing nothing in the file whose text it did not find once, when OLD
is found any other number of times; the files are read and written with LF.
"""

import sys
from pathlib import Path


def main() -> int:
    """Apply each triple in order; the exit status says whether all applied."""
    args = sys.argv[1:]
    if not args or len(args) % 3:
        print("usage: swap98.py FILE OLD NEW [FILE OLD NEW ...]", file=sys.stderr)
        return 2
    for i in range(0, len(args), 3):
        path, old, new = Path(args[i]), args[i + 1], args[i + 2]
        text = path.read_text(encoding="utf-8").replace("\r\n", "\n")
        found = text.count(old)
        if found != 1:
            print(f"swap98: {path.name}: {old!r} found {found} times", file=sys.stderr)
            return 1
        path.write_text(text.replace(old, new), encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
