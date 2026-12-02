"""Per-episode stage timing.

Usage: ``reset()`` at episode start, ``add(stage, seconds)`` or ``with timed(stage):``
inside the episode, and ``log_episode(episode, total_seconds)`` at episode end.
LVLM calls are added by ``src.vlm.CogVLM2`` under ``lvlm_<stage>``.
"""

import json
import logging
import time
from collections import defaultdict
from contextlib import contextmanager

_seconds = defaultdict(float)
_counts = defaultdict(int)


def reset():
    _seconds.clear()
    _counts.clear()


def add(stage, seconds):
    _seconds[stage] += float(seconds)
    _counts[stage] += 1


@contextmanager
def timed(stage):
    start = time.perf_counter()
    try:
        yield
    finally:
        add(stage, time.perf_counter() - start)


def snapshot():
    return ({k: round(v, 4) for k, v in sorted(_seconds.items())},
            dict(sorted(_counts.items())))


def log_episode(episode, total_seconds, **extra):
    seconds, counts = snapshot()
    record = {"episode": episode, "total_s": round(float(total_seconds), 4),
              "stages_s": seconds, "counts": counts}
    record.update(extra)
    logging.info("StageTiming: %s", json.dumps(record))
    return record
