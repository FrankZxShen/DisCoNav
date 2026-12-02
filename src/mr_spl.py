"""Measure MR-SR / MR-SPL from Habitat simulator states.

Reference paths are Habitat navmesh geodesics to the configured goal targets.
Actual paths sum each robot's simulator-position increments in metres, including
the terminal step. Efficiency uses the shortest reference path and the mean
actual path over all robots.
"""

import math

METRIC_VERSION = "mr_spl_geodesic_mean_path_v1"


def _nonnegative(value, name):
    value = float(value)
    if not math.isfinite(value) or value < 0:
        raise ValueError("{} must be finite and nonnegative, got {}".format(name, value))
    return value


def _position(value):
    point = [float(x) for x in value]
    if len(point) != 3 or not all(math.isfinite(x) for x in point):
        raise ValueError("expected a finite 3D simulator position, got {}".format(point))
    return point


def _reachable_distance(value, name):
    # JSON null denotes an unreachable goal.
    return None if value is None else _nonnegative(value, name)


def recompute_metrics(record):
    """Recompute MR-SR / MR-SPL from versioned, metre-valued measurements."""
    if record.get("metric_version") != METRIC_VERSION:
        raise ValueError("EpisodeResult metric_version must be {}".format(METRIC_VERSION))
    if record.get("path_length_unit") != "m":
        raise ValueError("EpisodeResult path_length_unit must be 'm'")
    reference = record["goal_reference"]
    if reference["distance_to"] not in ("VIEW_POINTS", "POINT"):
        raise ValueError("unsupported goal reference type")
    threshold = _nonnegative(reference["success_distance_m"], "success distance")
    robots = record["robots"]
    if not robots or [r["robot"] for r in robots] != list(range(1, len(robots) + 1)):
        raise ValueError("EpisodeResult must contain every robot in index order")
    if record["num_robots"] != len(robots):
        raise ValueError("EpisodeResult robot count mismatch")
    optimal, actual, successes = [], [], []
    for robot in robots:
        distance = _reachable_distance(robot["optimal_path_length_m"], "optimal path")
        if distance is not None:
            optimal.append(distance)
        actual.append(_nonnegative(robot["actual_path_length_m"], "actual path"))
        final_distance = _reachable_distance(robot["final_distance_to_goal_m"], "final goal distance")
        action = robot["last_action"]
        if action is not None and (isinstance(action, bool) or not isinstance(action, int) or action < 0):
            raise ValueError("invalid last_action")
        stopped = action == 0
        if type(robot["stop_called"]) is not bool or robot["stop_called"] != stopped:
            raise ValueError("STOP flag does not match the robot's last action")
        success = int(stopped and final_distance is not None and final_distance <= threshold)
        if robot["success"] != success:
            raise ValueError("robot success does not match its own STOP and goal distance")
        successes.append(success)
    if not optimal:
        raise ValueError("no robot has a reachable goal; MR-SPL reference is undefined")
    shortest = min(optimal)
    mean_path = math.fsum(actual) / len(actual)
    success = int(any(successes))
    denominator = max(shortest, mean_path)
    efficiency = 1.0 if denominator == 0 else shortest / denominator
    result = {"episode_success": success, "episode_spl": success * efficiency,
              "reference_path_length_m": shortest, "mean_actual_path_length_m": mean_path}
    for name, value in result.items():
        if name in record and not math.isclose(float(record[name]), value, rel_tol=1e-9, abs_tol=1e-12):
            raise ValueError("stored {} disagrees with raw MR-SPL fields".format(name))
    return result


class MRSPLTracker:
    """Read simulator state after reset and every env.step, including STOP."""

    def __init__(self, env, num_robots, distance_to, success_distance):
        if num_robots < 1:
            raise ValueError("MR-SPL requires at least one robot")
        if distance_to not in ("VIEW_POINTS", "POINT"):
            raise ValueError("unsupported DISTANCE_TO: {}".format(distance_to))
        self.sim = env.sim
        self.num_robots = num_robots
        self.success_distance = _nonnegative(success_distance, "success distance")
        goals = env.current_episode.goals
        if distance_to == "VIEW_POINTS":
            targets = [view.agent_state.position for goal in goals for view in goal.view_points]
        else:
            targets = [goal.position for goal in goals]
        if not targets:
            raise ValueError("episode has no {} goal targets".format(distance_to))
        self.targets = [_position(target) for target in targets]
        self.goal_reference = {"distance_to": distance_to,
                               "success_distance_m": self.success_distance,
                               "target_count": len(self.targets),
                               "source": "HabitatSim.geodesic_distance"}
        self.start_positions = self._positions()
        self.previous_positions = [list(p) for p in self.start_positions]
        self.optimal_paths = [self._goal_distance(p) for p in self.start_positions]
        if all(distance is None for distance in self.optimal_paths):
            raise ValueError("no robot has a reachable goal; MR-SPL reference is undefined")
        self.actual_paths = [0.0] * num_robots
        self.last_actions = [None] * num_robots
        self.num_steps = 0

    def _positions(self):
        return [_position(self.sim.get_agent_state(agent_id=i).position)
                for i in range(self.num_robots)]

    def _goal_distance(self, position):
        # Do not reuse/mutate episode._shortest_path_cache from environment measures.
        distance = float(self.sim.geodesic_distance(position, self.targets))
        if distance == math.inf:
            return None
        return _nonnegative(distance, "Habitat geodesic distance")

    def update(self, actions):
        """Call after env.step(actions); this method never takes actions."""
        if len(actions) != self.num_robots:
            raise ValueError("one action per robot is required")
        positions = self._positions()
        for i, position in enumerate(positions):
            self.actual_paths[i] += math.dist(self.previous_positions[i], position)
        self.previous_positions = positions
        self.last_actions = [int(action) for action in actions]
        self.num_steps += 1

    def snapshot(self):
        robots = []
        for i in range(self.num_robots):
            final_distance = self._goal_distance(self.previous_positions[i])
            stopped = self.last_actions[i] == 0
            robots.append({
                "robot": i + 1,
                "start_position_m": self.start_positions[i],
                "final_position_m": self.previous_positions[i],
                "optimal_path_length_m": self.optimal_paths[i],
                "actual_path_length_m": self.actual_paths[i],
                "final_distance_to_goal_m": final_distance,
                "last_action": self.last_actions[i],
                "stop_called": stopped,
                "success": int(stopped and final_distance is not None
                               and final_distance <= self.success_distance),
            })
        record = {"metric_version": METRIC_VERSION, "path_length_unit": "m",
                  "goal_reference": dict(self.goal_reference), "num_robots": self.num_robots,
                  "num_steps": self.num_steps, "robots": robots}
        record.update(recompute_metrics(record))
        return record
