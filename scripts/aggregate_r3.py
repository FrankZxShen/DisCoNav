#!/usr/bin/env python
"""Aggregate MR-SR / MR-SPL over episodes common to all runs.

    python scripts/aggregate_r3.py VLM_EXP/r3_controls/*/logs/seed_*/output.log [--json]

Each log path must look like .../<config>/logs/seed_<seed>/output.log.
Values are recomputed from versioned, metre-valued EpisodeResult fields.
Episodes are identified by (scene_id, episode_id) from ``EpisodeResult``. Every run is
evaluated on the intersection of finished episodes over all given runs, then
each config reports mean ± sample std (ddof=1) over its seeds.
"""

import argparse
import json
import math
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.mr_spl import METRIC_VERSION, recompute_metrics

MARKER = "EpisodeResult: "


def load(path, protocols=None):
    results = {}
    protocols = set() if protocols is None else protocols
    with open(path, encoding="utf-8", errors="replace") as handle:
        for line_number, line in enumerate(handle, 1):
            index = line.find(MARKER)
            if index < 0:
                continue
            try:
                record = json.loads(line[index + len(MARKER):])
                metrics = recompute_metrics(record)
                reference = record["goal_reference"]
                if not math.isclose(reference["success_distance_m"], 0.2, rel_tol=0, abs_tol=1e-12):
                    raise ValueError("MR-SR / MR-SPL evaluation requires success distance 0.2 m")
                protocols.add((reference["distance_to"], reference["success_distance_m"], record["num_robots"]))
                if len(protocols) != 1:
                    raise ValueError("mixed goal references, thresholds, or robot counts")
                key = (record["scene_id"], record["episode_id"])
                if not all(key):
                    raise ValueError("missing scene/episode identity")
                if key in results:
                    raise ValueError("duplicate scene/episode identity: {}".format(key))
                results[key] = (metrics["episode_success"], metrics["episode_spl"])
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError("{}:{}: {}".format(path, line_number, error)) from error
    if not results:
        raise ValueError("{}: no EpisodeResult records".format(path))
    return results


def run_label(path):
    match = re.search(r"([^/]+)/logs/seed_(\d+)/output\.log$", path)
    if not match:
        raise ValueError(f"cannot read config/seed from {path}")
    return match.group(1), int(match.group(2))


def mean_std(values):
    if len(values) < 2:
        return round(values[0], 4) if values else None, None
    return round(statistics.fmean(values), 4), round(statistics.stdev(values), 4)


def aggregate(paths):
    protocols = set()
    runs = {run_label(p): load(p, protocols) for p in paths}
    common = set.intersection(*(set(r) for r in runs.values())) if runs else set()
    per_run, per_config = {}, defaultdict(lambda: {"SR": [], "SPL": []})
    for (config, seed), results in sorted(runs.items()):
        sr = statistics.fmean(results[k][0] for k in common) if common else None
        spl = statistics.fmean(results[k][1] for k in common) if common else None
        per_run[f"{config}/seed_{seed}"] = {"finished": len(results), "SR": round(sr, 4) if sr is not None else None,
                                           "SPL": round(spl, 4) if spl is not None else None}
        if common:
            per_config[config]["SR"].append(sr)
            per_config[config]["SPL"].append(spl)
    table = {c: {"seeds": len(v["SR"]), "SR": mean_std(v["SR"]), "SPL": mean_std(v["SPL"])}
             for c, v in per_config.items()}
    return {"metric_version": METRIC_VERSION, "common_episodes": len(common), "runs": per_run, "configs": table}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("logs", nargs="+")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    result = aggregate(args.logs)
    if args.json:
        print(json.dumps(result, indent=2))
        return 0
    print(f"common episodes: {result['common_episodes']}")
    print("| config | seeds | MR-SR (mean ± std) | MR-SPL (mean ± std) |")
    print("|---|---|---|---|")
    for config, row in sorted(result["configs"].items()):
        sr, spl = row["SR"], row["SPL"]
        print(f"| {config} | {row['seeds']} | {sr[0]} ± {sr[1]} | {spl[0]} ± {spl[1]} |")
    for name, row in result["runs"].items():
        print(f"  {name}: finished {row['finished']}, SR {row['SR']}, SPL {row['SPL']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
