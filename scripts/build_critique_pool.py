#!/usr/bin/env python
"""Build the random-critique pool from logs of full-method (critique) runs.

    python scripts/build_critique_pool.py VLM_EXP/r3_controls/critique/logs/*/output.log \
        -o data/critique_pool.jsonl

Every successfully parsed ``RefuterOutput`` record with a non-empty
``rebuttal_reason`` and ``recommendation`` becomes one pool entry. The entry
keeps its episode index so that sampling can exclude the current episode.
"""

import argparse
import json
import sys
from pathlib import Path

MARKER = "RefuterOutput: "


def iter_records(paths):
    for path in paths:
        with open(path, encoding="utf-8", errors="replace") as handle:
            for line in handle:
                index = line.find(MARKER)
                if index < 0:
                    continue
                try:
                    yield json.loads(line[index + len(MARKER):])
                except json.JSONDecodeError:
                    continue


def build_pool(paths):
    pool, seen = [], set()
    for record in iter_records(paths):
        reason = (record.get("rebuttal_reason") or "").strip()
        recommendation = (record.get("recommendation") or "").strip()
        if not record.get("parsed") or not reason or not recommendation:
            continue
        key = (reason, recommendation)
        if key in seen:
            continue
        seen.add(key)
        pool.append({"episode": record.get("episode"),
                     "rebuttal_reason": reason,
                     "recommendation": recommendation})
    return pool


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("logs", nargs="+")
    parser.add_argument("-o", "--output", default="data/critique_pool.jsonl")
    args = parser.parse_args(argv)
    pool = build_pool(args.logs)
    if not pool:
        print("no parsed critiques found", file=sys.stderr)
        return 1
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as handle:
        for entry in pool:
            handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
    episodes = {entry["episode"] for entry in pool}
    print(f"wrote {len(pool)} critiques from {len(episodes)} episodes to {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
