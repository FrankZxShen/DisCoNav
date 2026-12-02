"""Tests for discussion modes, allocation modes and RNG order.

These run without Habitat or a GPU. They verify that the default (critique/vcg)
path is unchanged and that each new mode behaves as specified in the task book.
"""

import json
import sys
import types
import unittest
from unittest.mock import patch

sys.modules.setdefault('cv2', types.ModuleType('cv2'))

from src.GDP_agent import Coordinator, RobotAgent


class RecordingVLM:
    """Deterministic VLM that records every COT3 call (prompt + probabilities)."""

    def __init__(self):
        self.calls = []

    def COT3(self, **kwargs):
        self.calls.append(kwargs)
        if kwargs.get('return_string_probabilities') is None:
            return None, json.dumps({
                'rebuttal': {'rebuttal_reason': 'pooled_or_generated'},
                'required_adjustment': {'new_target': 'B', 'recommendation': 'consider B'},
            })
        return [0.0, 1.0, 0.0, 0.0], 'B'


class ModeSetup(unittest.TestCase):
    def make_coordinator(self, vlm=None, **parameters):
        vlm = vlm or RecordingVLM()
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
        return coordinator, vlm

    @staticmethod
    def cot(i):
        return dict(Meta_Prompt='m', Frontier_Choice_Prompt='c', Meta_Choice='A',
                    Choice_Reason='r', sem_map_frontier=None)


class DiscussionModeTests(ModeSetup):
    def test_none_skips_critique_and_keeps_ds(self):
        coordinator, vlm = self.make_coordinator(discussion_mode='none', voting_alpha=1.0)
        with patch('src.GDP_agent.random.randint', return_value=2):
            coordinator.run_r2_discussion([self.cot(0), self.cot(1)])
        self.assertEqual(len(vlm.calls), 0, 'none mode must not call the VLM in R2')
        self.assertAlmostEqual(coordinator.r3_inputs[1]['A'], 1.0)
        self.assertAlmostEqual(coordinator.r3_inputs[2]['B'], 0.8)

    def test_self_reassess_uses_neutral_prompt_and_same_refuter_draw(self):
        coordinator, vlm = self.make_coordinator(discussion_mode='self_reassess', voting_alpha=1.0)
        with patch('src.GDP_agent.random.randint', return_value=2) as rand:
            coordinator.run_r2_discussion([self.cot(0), self.cot(1)])
        rand.assert_called_once_with(1, 2)
        thinker_calls = [c for c in vlm.calls if c.get('return_string_probabilities') is not None]
        self.assertEqual(len(thinker_calls), 1, 'one thinker re-examines (same count as critique)')
        prompt = thinker_calls[0]['User_Prompt3']
        self.assertIn('Re-examine', prompt)
        self.assertNotIn('rebuttal', prompt.lower())
        # refuter (robot 2) keeps its own DS: voting alpha=1 gives normalized origin.
        self.assertAlmostEqual(coordinator.r3_inputs[2]['A'], 0.2)
        self.assertAlmostEqual(coordinator.r3_inputs[2]['B'], 0.8)

    def test_random_critique_samples_pool_and_keeps_thinker_flow(self):
        vlm = RecordingVLM()
        coordinator, _ = self.make_coordinator(vlm=vlm, discussion_mode='random_critique',
                                               voting_alpha=1.0)
        coordinator.critique_pool = [
            {'episode': 1, 'rebuttal_reason': 'r1', 'recommendation': 'c1'},
            {'episode': 2, 'rebuttal_reason': 'r2', 'recommendation': 'c2'},
        ]
        with patch('src.GDP_agent.random.randint', return_value=2) as rand, \
             patch('src.GDP_agent.random.choice', side_effect=lambda seq: seq[0]):
            coordinator.run_r2_discussion([self.cot(0), self.cot(1)])
        rand.assert_called_once_with(1, 2)
        thinker_calls = [c for c in vlm.calls if c.get('return_string_probabilities') is not None]
        self.assertEqual(len(thinker_calls), 1)
        # thinker prompt carries the pooled rebuttal, not a generated one.
        self.assertIn('r1', thinker_calls[0]['User_Prompt3'])

    def test_critique_default_unchanged(self):
        coordinator, vlm = self.make_coordinator()  # default critique
        with patch('src.GDP_agent.random.randint', return_value=2):
            coordinator.run_r2_discussion([self.cot(0), self.cot(1)])
        # critique: one refuter call (no probabilities) + one thinker call (A-D).
        self.assertEqual(len(vlm.calls), 2)


class AllocationModeTests(ModeSetup):
    def test_independent_allows_conflicts(self):
        coordinator, _ = self.make_coordinator(allocation='independent')
        coordinator.r3_inputs = {1: {'A': .7, 'B': .3}, 2: {'A': .8, 'B': .2}}
        coordinator.run_r3_discussion()
        self.assertEqual(coordinator.Final_Decision, {1: 'A', 2: 'A'})
        self.assertEqual(coordinator.Final_Bundles, {1: ('A',), 2: ('A',)})
        self.assertIsNotNone(coordinator.auction_result)
        self.assertTrue(coordinator.auction_result.settled)

    def test_hungarian_is_one_to_one(self):
        coordinator, _ = self.make_coordinator(allocation='hungarian')
        coordinator.r3_inputs = {1: {'A': .7, 'B': .3}, 2: {'A': .4, 'B': .6}}
        coordinator.run_r3_discussion()
        self.assertEqual(coordinator.Final_Decision, {1: 'A', 2: 'B'})
        self.assertEqual(coordinator.Final_Bundles, {1: ('A',), 2: ('B',)})

    def test_vcg_default_unchanged(self):
        coordinator, _ = self.make_coordinator()  # default vcg
        coordinator.r3_inputs = {1: {'A': .7, 'B': .3}, 2: {'A': .2, 'B': .1}}
        result = coordinator.run_r3_discussion()
        self.assertEqual(coordinator.Final_Bundles, {1: ('A', 'B'), 2: ()})
        self.assertIsNotNone(result)
        self.assertTrue(result.settled)


if __name__ == '__main__':
    unittest.main()
