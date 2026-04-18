from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd


def main() -> int:
    if len(sys.argv) < 3:
        print("usage: inspect_stata_values.py <stata-file> <column> [column ...]")
        return 1

    path = Path(sys.argv[1])
    columns = sys.argv[2:]
    frame = pd.read_stata(path, columns=columns, convert_categoricals=True)
    for column in columns:
        print(f"## {column}")
        values = frame[column].astype(str).value_counts(dropna=False).head(30)
        for idx, count in values.items():
            print(f"{idx}\t{count}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
