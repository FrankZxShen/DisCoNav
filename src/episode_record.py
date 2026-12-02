"""Per-episode MR-SR / MR-SPL with raw simulator measurements."""

import json
import logging


def episode_identity(env):
    episode = env.current_episode
    return {
        "episode_id": str(episode.episode_id),
        "scene_id": str(episode.scene_id),
        "object_category": getattr(episode, "object_category", None),
    }


def log_episode_result(index, env, tracker):
    # Measurement errors stop evaluation instead of silently omitting episodes.
    record = {"episode": index}
    record.update(episode_identity(env))
    record.update(tracker.snapshot())
    logging.info("EpisodeResult: %s", json.dumps(record, allow_nan=False))
    return record
