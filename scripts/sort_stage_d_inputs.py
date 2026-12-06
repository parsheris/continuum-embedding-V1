#!/usr/bin/env python3
"""Sort Stage D inputs by length to reduce tokenizer padding."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="data/stage_d/inputs.jsonl")
    parser.add_argument("--out", default="data/stage_d/inputs_sorted.jsonl")
    args = parser.parse_args()

    rows = []
    with open(args.input, encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            length = max(len(row["query"]), len(row["positive"]))
            rows.append((length, line))
    rows.sort(key=lambda item: item[0])

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for _, line in rows:
            f.write(line)

    print(
        json.dumps(
            {
                "input": str(Path(args.input).resolve()),
                "out": str(out_path.resolve()),
                "rows": len(rows),
                "min_chars": rows[0][0] if rows else 0,
                "max_chars": rows[-1][0] if rows else 0,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
