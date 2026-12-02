#!/usr/bin/env python
"""Summarize navigation metrics, LVLM scores, discussion events, and timing.

    python scripts/summarize_r3_logs.py <output.log> [--json]

Reports
  * navigation: MR-SR and MR-SPL computed from versioned EpisodeResult fields.
  * scores: per-stage Yes/No and A-D statistics, answer/score agreement, and
    fallback counts. ES updates history-node scores. JS statistics describe
    navigation-mode decisions after warm-up.
  * timing: per-stage times and total runtime divided by finished episodes.
  * discussion: refuter parsing, abstention decisions, and bundle sizes.
"""

import argparse
import ast
import json
import re
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.mr_spl import METRIC_VERSION, recompute_metrics


def fused_yes(scores, answer):
    # Same rule as src.SystemPrompt.Perception_weight_decision (Yes component).
    x, y = scores
    if answer == "Yes":
        yes, no = x, y * (1 - x)
    else:
        yes, no = x * (1 - y), y
    total = yes + no
    return None if total == 0 else yes / total


def parse_answer(call):
    if call.get("parsed"):
        return call["parsed"]
    text = call.get("text") or ""
    return "Yes" if "Yes" in text else ("No" if "No" in text else "Neither")


def tagged_lines(path, markers):
    with open(path, encoding="utf-8", errors="replace") as handle:
        for line in handle:
            for marker in markers:
                index = line.find(marker)
                if index >= 0:
                    yield marker, line[index + len(marker):].strip()
                    break


def last_float(path, key):
    value, pattern = None, re.compile(re.escape(key) + r":\s*([0-9.]+)")
    with open(path, encoding="utf-8", errors="replace") as handle:
        for line in handle:
            for match in pattern.finditer(line):
                value = float(match.group(1))
    return value


def last_time_seconds(path):
    value, pattern = None, re.compile(r"Time:\s*(\d+)d\s*(\d+)h\s*(\d+)m\s*(\d+)s")
    with open(path, encoding="utf-8", errors="replace") as handle:
        for line in handle:
            match = pattern.search(line)
            if match:
                d, h, m, s = map(int, match.groups())
                value = ((d * 24 + h) * 60 + m) * 60 + s
    return value


def summarize(path):
    markers = ("VLMCall: ", "JSBranch: ", "StageTiming: ", "EpisodeResult: ",
               "DiscussionTrigger: ", "RefuterOutput: ", "BundleExecution: ")
    calls, branches, timings, episodes, triggers, refuters, installs = [], [], [], [], [], [], []
    pending_js = None
    for marker, payload in tagged_lines(path, markers):
        if marker == "BundleExecution: ":
            try:
                event = ast.literal_eval(payload)
            except (ValueError, SyntaxError):
                continue
            if isinstance(event, dict) and event.get("event") == "installed":
                installs.append(event)
            continue
        record = json.loads(payload)
        if marker == "VLMCall: ":
            calls.append(record)
            if record.get("stage") == "judgment" and record.get("kind") == "yesno":
                pending_js = record
        elif marker == "JSBranch: ":
            record["judgment_call"], pending_js = pending_js, None
            branches.append(record)
        elif marker == "StageTiming: ":
            timings.append(record)
        elif marker == "EpisodeResult: ":
            episodes.append(record)
        elif marker == "DiscussionTrigger: ":
            triggers.append(record)
        else:
            refuters.append(record)

    out = {"log": path}
    out["navigation"] = {
        "episodes": len(episodes), "metric_version": METRIC_VERSION,
        "MR_SR": None, "MR_SPL": None,
        "log_multi_MR_SR": last_float(path, "multi_MR_SR"),
        "log_multi_MR_SPL": last_float(path, "multi_MR_SPL"),
        "log_Target_Correction_Rate": last_float(path, "Target_Correction_Rate"),
    }
    try:
        measured = [recompute_metrics(e) for e in episodes]
        protocols = {(e["goal_reference"]["distance_to"], e["goal_reference"]["success_distance_m"],
                      e["num_robots"]) for e in episodes}
        if len(protocols) > 1 or any(abs(p[1] - 0.2) > 1e-12 for p in protocols):
            raise ValueError("mixed evaluation protocols or success threshold differs from 0.2 m")
        if measured:
            out["navigation"]["MR_SR"] = round(statistics.fmean(e["episode_success"] for e in measured), 4)
            out["navigation"]["MR_SPL"] = round(statistics.fmean(e["episode_spl"] for e in measured), 4)
    except (KeyError, TypeError, ValueError) as error:
        out["navigation"]["metric_error"] = str(error)
        out["navigation"]["log_multi_Total_SR"] = last_float(path, "multi_Total_SR")
        out["navigation"]["log_multi_SoftSPL"] = last_float(path, "multi_SoftSPL")


    yesno = defaultdict(Counter)
    for call in calls:
        if call.get("kind") != "yesno":
            continue
        stats = yesno[call.get("stage", "unknown")]
        stats["n"] += 1
        stats[f"fallback_{call.get('fallback')}"] += 1
        answer = parse_answer(call)
        stats[f"answer_{answer}"] += 1
        if (call.get("text") or "").lstrip().startswith(("Yes", "No")):
            stats["answer_starts_yes_no"] += 1
        scores = call.get("scores")
        if scores and len(scores) == 2 and answer != "Neither" and call.get("fallback") != "random":
            stats["valid"] += 1
            if (scores[0] >= scores[1]) != (answer == "Yes"):
                stats["answer_vs_argmax_disagree"] += 1
    abcd = defaultdict(Counter)
    for call in calls:
        if call.get("kind") == "abcd":
            stats = abcd[call.get("stage", "unknown")]
            stats["n"] += 1
            stats[f"fallback_{call.get('fallback')}"] += 1
    out["yesno_by_stage"] = {k: dict(v) for k, v in yesno.items()}
    out["abcd_by_stage"] = {k: dict(v) for k, v in abcd.items()}

    js = Counter()
    for branch in branches:
        js["decisions"] += 1
        if branch.get("warmup"):
            js["warmup_forced_frontier"] += 1
            continue
        js["post_warmup"] += 1
        js[f"post_warmup_mode_{branch.get('mode')}"] += 1
        call = branch.get("judgment_call")
        if not call or not call.get("scores") or len(call["scores"]) != 2:
            js["post_warmup_without_judgment_call"] += 1
            continue
        answer, beta = parse_answer(call), branch.get("beta", 0.3)
        if answer == "Neither":
            js["post_warmup_answer_neither"] += 1
            continue
        js["post_warmup_judged"] += 1
        if call.get("fallback") == "random":
            js["post_warmup_judged_random_fallback"] += 1
        executed = branch["js"] >= beta
        if executed != (answer == "Yes"):
            js["mode_differs_from_answer_only"] += 1
        if executed != (call["scores"][0] >= beta):
            js["mode_differs_from_score_only"] += 1
    out["js_branch"] = dict(js)

    if timings:
        def mean(fn):
            return round(statistics.fmean(fn(t) for t in timings), 2)
        st = lambda t, k: t["stages_s"].get(k, 0.0)
        disc_other = lambda t: st(t, "discussion_total") - st(t, "lvlm_refuter") - st(t, "lvlm_thinker") - st(t, "allocation")
        measured = lambda t: sum(v for k, v in t["stages_s"].items() if k.startswith("lvlm_") or k in ("allocation", "simulation"))
        total_time = last_time_seconds(path)
        out["mean_seconds_per_episode"] = {
            "episodes": len(timings),
            "T_episode_record": mean(lambda t: t["total_s"]),
            "T_wall_clock_per_episode": round(total_time / len(timings), 2) if total_time else None,
            "lvlm_perception": mean(lambda t: st(t, "lvlm_perception")),
            "lvlm_judgment": mean(lambda t: st(t, "lvlm_judgment")),
            "lvlm_decision": mean(lambda t: st(t, "lvlm_decision") + st(t, "lvlm_decision_reason")),
            "lvlm_discussion_refuter": mean(lambda t: st(t, "lvlm_refuter")),
            "lvlm_discussion_thinker": mean(lambda t: st(t, "lvlm_thinker")),
            "discussion_other": mean(disc_other),
            "allocation": mean(lambda t: st(t, "allocation")),
            "simulation": mean(lambda t: st(t, "simulation")),
            "other_mapping_detection_planning_vis": mean(lambda t: t["total_s"] - measured(t) - disc_other(t)),
        }

    rounds = defaultdict(list)
    for event in installs:
        rounds[event.get("round_id")].append(len(event.get("targets") or []))
    out["discussion"] = {
        "triggers": len(triggers),
        "refuter_calls": len(refuters),
        "refuter_parse_failed": sum(1 for r in refuters if not r.get("parsed")),
        "refuter_protocol": dict(Counter(t.get("refuter_protocol") for t in triggers)),
        "abstention_decisions": dict(Counter(str(r.get("decision")).lower() for r in refuters
                                             if r.get("refuter_protocol") == "abstention")),
        "installed_rounds": len(rounds),
        "rounds_with_an_empty_bundle": sum(1 for sizes in rounds.values() if 0 in sizes),
    }
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("logs", nargs="+")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    results = [summarize(path) for path in args.logs]
    if args.json:
        print(json.dumps(results, indent=2))
    else:
        for result in results:
            print(f"== {result['log']}")
            for key, value in result.items():
                if key != "log":
                    print(f"  {key}: {json.dumps(value)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
