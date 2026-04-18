from __future__ import annotations

import sys
from pathlib import Path

from pandas.io.stata import StataReader


def main() -> int:
    if len(sys.argv) < 2:
        print("usage: inspect_stata_vars.py <stata-file> [pattern ...]")
        return 1

    path = Path(sys.argv[1])
    patterns = [p.lower() for p in sys.argv[2:]]
    reader = StataReader(str(path))
    labels = reader.variable_labels()

    for name, label in labels.items():
        hay = f"{name} {label}".lower()
        if patterns and not any(p in hay for p in patterns):
            continue
        safe = f"{name}\t{label}\n".encode("utf-8", errors="replace")
        sys.stdout.buffer.write(safe)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
