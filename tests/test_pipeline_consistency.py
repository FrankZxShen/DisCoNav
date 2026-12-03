"""Consistency tests for preference fusion, winner determination, and discussion.

These tests exercise the exact-winner-determination, the uniform valuation
scale, the lambda fusion direction, the refuter's unchanged DS, and the
discussion entry chain. They do not require Habitat or a GPU.
"""

import json
import random
import sys
import types
import unittest
from itertools import combinations
from unittest.mock import patch

sys.modules.setdefault('cv2', types.ModuleType('cv2'))

from src.GDP_agent import (
    Coordinator, RobotAgent, optimal_weighted_combination,
)
from src.target_auction import PriorityAuctionSystem
from src.bundle_execution import BundleExecution
from src.auction_navigation import install_settled_bundles


class FakeVLM:
    """Deterministic VLM: refuter JSON via COT3(None), thinker scores via COT3(A-D)."""

    def COT3(self, **kwargs):
        if kwargs.get('return_string_probabilities') is None:
            return None, json.dumps({
                'rebuttal': {'rebuttal_reason': 'comparison'},
                'required_adjustment': {'new_target': 'B', 'recommendation': 'consider B'},
            })
        return [0.0, 1.0, 0.0, 0.0], 'B'


def brute_force_welfare(agents, targets, r3_inputs, scale):
    n = len(targets)

    def bundle_value(robot, mask):
        bundle = [targets[i] for i in range(n) if mask & (1 << i)]
        return scale * sum(r3_inputs[robot].get(t, 0.0) for t in bundle)

    best = -1.0
    for mask1 in range(1 << n):
        v1 = bundle_value(agents[0], mask1)
        for mask2 in range(1 << n):
            if mask1 & mask2:
                continue
            best = max(best, v1 + bundle_value(agents[1], mask2))
    return best


class CoordinatorSetup(unittest.TestCase):
    def make_coordinator(self, **parameters):
        vlm = FakeVLM()
        robots = [RobotAgent(i, vlm) for i in (1, 2)]
        frontiers = {'frontier_0': '<centroid: (0, 0), number: 5>',
                     'frontier_1': '<centroid: (10, 0), number: 5>'}
        for robot in robots:
            robot.navigation_mode = 'frontier'
            robot.target_point = 'A'
            robot.target_object = 'chair'
            robot.DS = .8
            robot.JS = .8
            robot.origin_Decision_PR = [1., 0., 0., 0.] if robot.id == 1 else [.2, .8, 0., 0.]
            robot.frontier_coords = [frontiers, frontiers]
        coordinator = Coordinator(robots, vlm, **parameters)
        coordinator.available_targets = ['A', 'B']
        coordinator.robot_positions = {1: (0, 0), 2: (10, 0)}
        coordinator.run_discussion(['first proposal', 'second proposal'])
        return coordinator, frontiers


class FusionDirectionTests(CoordinatorSetup):
    def test_lambda_applies_to_updated_ds_prime(self):
        lam = 0.3
        updated = [0.0, 1.0, 0.0, 0.0]   # DS'
        origin = [1.0, 0.0, 0.0, 0.0]    # DS
        fused = optimal_weighted_combination(updated, origin, weights=(lam, 1.0 - lam))
        self.assertAlmostEqual(fused[0], 0.7)  # (1-lam) * origin[0]
        self.assertAlmostEqual(fused[1], 0.3)  # lam * updated[1]

        # Coordinator wires decision_lambda onto DS' (Last_Choice), not DS.
        # voting_alpha=1.0 isolates the semantic score from the distance term.
        coordinator, _ = self.make_coordinator(decision_lambda=lam, voting_alpha=1.0)
        cot = dict(Meta_Prompt='m', Frontier_Choice_Prompt='c', Meta_Choice='A',
                   Choice_Reason='r', sem_map_frontier=None)

        coordinator.decision_lambda = 1.0
        coordinator.run_discussion(['first proposal', 'second proposal'])
        with patch('src.GDP_agent.random.randint', return_value=2):
            coordinator.run_r2_discussion([cot, cot])
        self.assertEqual(coordinator.r3_inputs[1], {'A': 0.0, 'B': 1.0})  # pure DS'
        coordinator.decision_lambda = 0.0
        coordinator.run_discussion(['first proposal', 'second proposal'])
        with patch('src.GDP_agent.random.randint', return_value=2):
            coordinator.run_r2_discussion([cot, cot])
        self.assertEqual(coordinator.r3_inputs[1], {'A': 1.0, 'B': 0.0})  # pure DS


class ExactWinnerDeterminationTests(unittest.TestCase):
    def test_exact_wdp_matches_brute_force(self):
        rng = random.Random(2026)
        for _ in range(50):
            targets = ['A', 'B', 'C', 'D']
            r3 = {1: {t: rng.random() for t in targets},
                  2: {t: rng.random() for t in targets}}
            system = PriorityAuctionSystem([1, 2], targets, r3, valuation_scale=1.0)
            self.assertAlmostEqual(
                system.solve_winner_determination(),
                brute_force_welfare([1, 2], targets, r3, scale=1.0),
                places=10,
            )

    def test_uniform_scale_no_capacity_matches_per_frontier_argmax(self):
        rng = random.Random(7)
        targets = ['A', 'B', 'C', 'D']
        for _ in range(50):
            r3 = {1: {t: rng.random() for t in targets},
                  2: {t: rng.random() for t in targets}}
            system = PriorityAuctionSystem([1, 2], targets, r3,
                                           valuation_scale=0.8,
                                           max_targets_per_robot=None)
            system.auction_process()
            settled = system.get_settled_result()
            expected = {}
            for t in targets:
                winner = max([1, 2], key=lambda a: r3[a].get(t, -1.0))
                expected.setdefault(winner, []).append(t)
            for agent in (1, 2):
                self.assertEqual(sorted(settled.bundles[agent]),
                                 sorted(expected.get(agent, [])))


class DiscussionChainTests(CoordinatorSetup):
    def test_discussion_chain_order_and_bundle_install(self):
        coordinator, frontiers = self.make_coordinator()
        cot = dict(Meta_Prompt='m', Frontier_Choice_Prompt='c', Meta_Choice='A',
                   Choice_Reason='r', sem_map_frontier=None)

        order = []
        originals = {
            name: getattr(Coordinator, name)
            for name in ('run_discussion', 'run_r2_discussion', 'run_r3_discussion')
        }

        def make_wrapper(name):
            def wrapper(self, *args, **kwargs):
                order.append(name)
                return originals[name](self, *args, **kwargs)
            return wrapper

        with patch.object(Coordinator, 'run_discussion', make_wrapper('run_discussion')), \
             patch.object(Coordinator, 'run_r2_discussion', make_wrapper('run_r2_discussion')), \
             patch.object(Coordinator, 'run_r3_discussion', make_wrapper('run_r3_discussion')):
            coordinator.run_discussion(['first proposal', 'second proposal'])
            with patch('src.GDP_agent.random.randint', return_value=2):
                coordinator.run_r2_discussion([cot, cot])
            coordinator.run_r3_discussion()

        self.assertEqual(order, ['run_discussion', 'run_r2_discussion', 'run_r3_discussion'])
        self.assertIsNotNone(coordinator.auction_result)
        self.assertTrue(coordinator.auction_result.settled)

        execution = BundleExecution()
        install_settled_bundles(execution, coordinator.auction_result, frontiers, round_id=1)
        self.assertTrue(execution.has_pending())


class RefuterDsTests(CoordinatorSetup):
    def test_refuter_keeps_own_ds(self):
        coordinator, _ = self.make_coordinator(voting_alpha=1.0)
        cot = dict(Meta_Prompt='m', Frontier_Choice_Prompt='c', Meta_Choice='A',
                   Choice_Reason='r', sem_map_frontier=None)
        # refuter = robot 2 (origin DS = [.2, .8]); thinker = robot 1.
        with patch('src.GDP_agent.random.randint', return_value=2):
            coordinator.run_r2_discussion([cot, cot])
        # Robot 2 must reflect its original DS, not the FakeVLM thinker scores [0,1].
        self.assertAlmostEqual(coordinator.r3_inputs[2]['A'], 0.2)
        self.assertAlmostEqual(coordinator.r3_inputs[2]['B'], 0.8)


if __name__ == '__main__':
    unittest.main()
