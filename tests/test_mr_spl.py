"""MR-SPL measurement tests; no Habitat, dataset, GPU, or LVLM required."""

import ast
import copy
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from src.mr_spl import METRIC_VERSION, MRSPLTracker, recompute_metrics
from src.episode_record import log_episode_result

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import aggregate_r3
import summarize_r3_logs


class FakeSim:
    def __init__(self, positions, distances):
        self.positions = positions
        self.distances = distances
        self.queries = []

    def get_agent_state(self, agent_id):
        return SimpleNamespace(position=self.positions[agent_id])

    def geodesic_distance(self, start, targets):
        self.queries.append((tuple(start), copy.deepcopy(targets)))
        return self.distances[tuple(start)]


def environment(positions, distances):
    sim = FakeSim(positions, distances)
    targets = [SimpleNamespace(agent_state=SimpleNamespace(position=[20, 0, 0])),
               SimpleNamespace(agent_state=SimpleNamespace(position=[30, 0, 0]))]
    goal = SimpleNamespace(position=[25, 0, 0], view_points=targets)
    return SimpleNamespace(sim=sim, current_episode=SimpleNamespace(
        episode_id="1", scene_id="scene/path", object_category="chair", goals=[goal]))


def raw_record(success=1, spl=0.5):
    record = {"metric_version": METRIC_VERSION, "path_length_unit": "m", "num_robots": 2,
              "goal_reference": {"distance_to": "VIEW_POINTS", "success_distance_m": 0.2},
              "scene_id": "scene/path", "episode_id": "1", "robots": []}
    for i in range(2):
        record["robots"].append({"robot": i + 1, "optimal_path_length_m": spl * 10 if success else 5,
            "actual_path_length_m": 10, "final_distance_to_goal_m": 0.2 if success and i == 0 else 2,
            "last_action": 0 if i == 0 else 1, "stop_called": i == 0,
            "success": int(bool(success) and i == 0)})
    record.update(recompute_metrics(record))
    return record


class TrackerTests(unittest.TestCase):
    def test_geodesic_reference_mean_all_paths_and_stop_boundary(self):
        env = environment([[0, 0, 0], [10, 0, 0]],
            {(0, 0, 0): 4, (10, 0, 0): 6, (4, 3, 0): 0.2, (10, 0, 10): 3})
        tracker = MRSPLTracker(env, 2, "VIEW_POINTS", 0.2)
        # True 3D displacement, including movement along the height axis.
        env.sim.positions = [[0, 3, 0], [10, 0, 4]]
        tracker.update([1, 1])
        env.sim.positions = [[4, 3, 0], [10, 0, 10]]
        tracker.update([1, 1])
        tracker.update([0, 3])  # global STOP does not move either robot
        record = tracker.snapshot()
        self.assertEqual(record["reference_path_length_m"], 4)
        self.assertEqual([r["actual_path_length_m"] for r in record["robots"]], [7, 10])
        self.assertEqual(record["mean_actual_path_length_m"], 8.5)
        self.assertEqual(record["episode_success"], 1)
        self.assertAlmostEqual(record["episode_spl"], 4 / 8.5)
        self.assertEqual(env.sim.queries[0][1], [[20.0, 0.0, 0.0], [30.0, 0.0, 0.0]])

    def test_stop_and_goal_distance_must_belong_to_same_robot(self):
        env = environment([[0, 0, 0], [10, 0, 0]], {(0, 0, 0): 0.1, (10, 0, 0): 4})
        tracker = MRSPLTracker(env, 2, "VIEW_POINTS", 0.2)
        tracker.update([3, 0])  # robot 1 is close but only robot 2 calls STOP
        record = tracker.snapshot()
        self.assertEqual(record["episode_success"], 0)
        self.assertEqual(record["episode_spl"], 0)

    def test_terminal_motion_is_counted_and_timeout_without_stop_fails(self):
        env = environment([[0, 0, 0]], {(0, 0, 0): 2, (1, 0, 0): 0.1})
        tracker = MRSPLTracker(env, 1, "POINT", 0.2)
        env.sim.positions = [[1, 0, 0]]  # env.step returned after the time limit
        tracker.update([1])
        record = tracker.snapshot()
        self.assertEqual(record["robots"][0]["actual_path_length_m"], 1)
        self.assertEqual(record["robots"][0]["final_position_m"], [1.0, 0.0, 0.0])
        self.assertEqual(record["episode_success"], 0)
        self.assertEqual(env.sim.queries[0][1], [[25.0, 0.0, 0.0]])

    def test_zero_reference_and_zero_path_has_unit_efficiency(self):
        env = environment([[0, 0, 0]], {(0, 0, 0): 0})
        tracker = MRSPLTracker(env, 1, "VIEW_POINTS", 0.2)
        tracker.update([0])
        self.assertEqual(tracker.snapshot()["episode_spl"], 1)
        self.assertEqual(tracker.actual_paths, [0.0])

    def test_zero_reference_with_nonzero_path_has_zero_efficiency(self):
        env = environment([[0, 0, 0]], {(0, 0, 0): 0, (1, 0, 0): 0})
        tracker = MRSPLTracker(env, 1, "VIEW_POINTS", 0.2)
        env.sim.positions = [[1, 0, 0]]
        tracker.update([1])
        tracker.update([0])
        self.assertEqual(tracker.snapshot()["episode_success"], 1)
        self.assertEqual(tracker.snapshot()["episode_spl"], 0)

    def test_unreachable_robot_is_explicit_and_still_in_path_mean(self):
        env = environment([[0, 0, 0], [10, 0, 0]],
                          {(0, 0, 0): 0.2, (10, 0, 0): math.inf, (14, 0, 0): math.inf})
        tracker = MRSPLTracker(env, 2, "VIEW_POINTS", 0.2)
        env.sim.positions = [[0, 0, 0], [14, 0, 0]]
        tracker.update([3, 1])
        tracker.update([0, 3])
        record = tracker.snapshot()
        self.assertIsNone(record["robots"][1]["optimal_path_length_m"])
        self.assertEqual(record["mean_actual_path_length_m"], 2)
        self.assertEqual(record["episode_spl"], 0.1)
        json.dumps(record, allow_nan=False)

    def test_bad_reference_has_no_fallback(self):
        for distance in (math.inf, math.nan, -1):
            env = environment([[0, 0, 0]], {(0, 0, 0): distance})
            with self.subTest(distance=distance), self.assertRaises(ValueError):
                MRSPLTracker(env, 1, "VIEW_POINTS", 0.2)
        env.current_episode.goals = []
        with self.assertRaisesRegex(ValueError, "no VIEW_POINTS"):
            MRSPLTracker(env, 1, "VIEW_POINTS", 0.2)

    def test_log_contains_raw_fields_and_propagates_measurement_errors(self):
        env = environment([[0, 0, 0]], {(0, 0, 0): 0})
        tracker = MRSPLTracker(env, 1, "VIEW_POINTS", 0.2)
        tracker.update([0])
        with self.assertLogs(level="INFO") as output:
            record = log_episode_result(0, env, tracker)
        logged = json.loads(output.output[0].split("EpisodeResult: ", 1)[1])
        self.assertEqual(logged, record)
        self.assertEqual(logged["scene_id"], "scene/path")
        self.assertEqual(logged["num_steps"], 1)
        env.sim.distances[(0, 0, 0)] = math.nan
        with self.assertRaises(ValueError):
            log_episode_result(1, env, tracker)

    def test_main_measures_after_step_and_uses_simulator_path_metric(self):
        tree = ast.parse((ROOT / "main.py").read_text())
        step = next(n for n in ast.walk(tree) if isinstance(n, ast.Call)
                    and isinstance(n.func, ast.Attribute) and ast.unparse(n.func) == "env.step")
        update = next(n for n in ast.walk(tree) if isinstance(n, ast.Call)
                      and isinstance(n.func, ast.Attribute) and ast.unparse(n.func) == "metric_tracker.update")
        self.assertGreater(update.lineno, step.lineno)
        self.assertEqual(ast.unparse(step.args[0]), ast.unparse(update.args[0]))
        self.assertFalse(any(isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                             and n.func.attr == "get_spl" for n in ast.walk(tree)))


class RecordAndAggregationTests(unittest.TestCase):
    def write_log(self, directory, lines, config="critique", seed=7):
        path = Path(directory) / config / "logs" / ("seed_%s" % seed) / "output.log"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(lines) + "\n")
        return str(path)

    def test_recomputes_raw_values_and_rejects_cached_mismatch(self):
        record = raw_record()
        record.pop("episode_spl")
        self.assertEqual(recompute_metrics(record)["episode_spl"], 0.5)
        record["episode_spl"] = 0.9
        with self.assertRaisesRegex(ValueError, "stored episode_spl"):
            recompute_metrics(record)

    def test_failed_episode_is_zero_even_if_another_robot_looks_successful(self):
        record = raw_record(0)
        self.assertEqual(recompute_metrics(record)["episode_spl"], 0)
        record["robots"][1]["success"] = 1
        with self.assertRaisesRegex(ValueError, "own STOP"):
            recompute_metrics(record)

    def test_aggregate_checks_versions_and_required_fields(self):
        unversioned = {"episode_success": 1, "episode_spl": 1, "scene_id": "s", "episode_id": "1"}
        missing = {"metric_version": METRIC_VERSION, "path_length_unit": "m"}
        with tempfile.TemporaryDirectory() as directory:
            good = self.write_log(directory, ["EpisodeResult: " + json.dumps(raw_record())])
            for bad in (unversioned, missing):
                other = self.write_log(directory, ["EpisodeResult: " + json.dumps(bad)], seed=42)
                with self.subTest(record=bad), self.assertRaises(ValueError):
                    aggregate_r3.aggregate([good, other])

    def test_aggregate_enforces_success_threshold(self):
        record = raw_record()
        record["goal_reference"]["success_distance_m"] = 0.3
        with tempfile.TemporaryDirectory() as directory:
            path = self.write_log(directory, ["EpisodeResult: " + json.dumps(record)])
            with self.assertRaisesRegex(ValueError, "0.2 m"):
                aggregate_r3.aggregate([path])

    def test_summary_reports_timing_for_unversioned_records(self):
        unversioned = {"episode_success": 1, "episode_spl": 0.7}
        with tempfile.TemporaryDirectory() as directory:
            path = self.write_log(directory, ["EpisodeResult: " + json.dumps(unversioned),
                                  "Time: 00d 00h 01m 40s,",
                                  'StageTiming: ' + json.dumps({'total_s': 100, 'stages_s': {}})])
            result = summarize_r3_logs.summarize(path)
        self.assertIn("metric_error", result["navigation"])
        self.assertIsNone(result["navigation"]["MR_SPL"])
        self.assertEqual(result["mean_seconds_per_episode"]["T_wall_clock_per_episode"], 100)


if __name__ == "__main__":
    unittest.main()
