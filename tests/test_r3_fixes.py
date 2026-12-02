"""Tests for the R3 fixes: independent-mode execution, aligned self-reassessment
prompt, critique pool, refuter protocols, logging, and
launcher flags. No Habitat, GPU, or LVLM server is needed."""

import json
import logging
import shlex
import re
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

sys.modules.setdefault('cv2', types.ModuleType('cv2'))
if 'torch' not in sys.modules:
    _torch = types.ModuleType('torch')
    _torch.cuda = types.SimpleNamespace(is_available=lambda: False)
    sys.modules['torch'] = _torch

from src.GDP_agent import Coordinator, RobotAgent
from src.SystemPrompt import R2_Decision_Update_Prompt
from src.bundle_execution import BundleExecution
from src.auction_navigation import install_settled_bundles
from src.discussion_modes import form_self_reassess_prompt, load_critique_pool, sample_critique
from src import stage_timer

ROOT = Path(__file__).resolve().parents[1]
FRONTIERS = {'frontier_0': '<centroid: (0, 0), number: 5>',
             'frontier_1': '<centroid: (10, 0), number: 5>'}


class ScriptedVLM:
    """COT3 stub: refuter calls get ``refuter_reply`` (str or list per call);
    thinker calls get fixed A-D scores. Records every call."""

    def __init__(self, refuter_reply=None, thinker_scores=(0.0, 1.0, 0.0, 0.0)):
        self.calls = []
        self.refuter_reply = refuter_reply if refuter_reply is not None else json.dumps({
            'rebuttal': {'target': 'A', 'rebuttal_reason': 'blocked by wall'},
            'required_adjustment': {'new_target': 'B', 'recommendation': 'go to B'}})
        self.thinker_scores = list(thinker_scores)

    def COT3(self, **kwargs):
        self.calls.append(dict(kwargs, stage=getattr(self, 'stage', None)))
        if kwargs.get('return_string_probabilities') is None:
            reply = self.refuter_reply
            if isinstance(reply, list):
                reply = reply.pop(0)
            return None, reply
        return list(self.thinker_scores), 'B'

    def refuter_calls(self):
        return [c for c in self.calls if c.get('return_string_probabilities') is None]

    def thinker_calls(self):
        return [c for c in self.calls if c.get('return_string_probabilities') is not None]


def cot(_):
    return dict(Meta_Prompt='m', Frontier_Choice_Prompt='c', Meta_Choice='A',
                Choice_Reason='r', sem_map_frontier=None)


def make_coordinator(vlm, targets=('A', 'A'), ds=(0.8, 0.6), positions=((0, 0), (10, 0)), **kw):
    robots = [RobotAgent(i, vlm) for i in (1, 2)]
    for robot, target, score in zip(robots, targets, ds):
        robot.navigation_mode = 'frontier'
        robot.target_point = target
        robot.target_object = 'chair'
        robot.DS = score
        robot.JS = .8
        robot.origin_Decision_PR = [1., 0., 0., 0.] if robot.id == 1 else [.2, .8, 0., 0.]
        robot.frontier_coords = [FRONTIERS, FRONTIERS]
    coordinator = Coordinator(robots, vlm, **kw)
    coordinator.available_targets = ['A', 'B']
    coordinator.robot_positions = {1: positions[0], 2: positions[1]}
    coordinator.run_discussion([f'reason of robot 1', f'reason of robot 2'])
    return coordinator


class IndependentExecutionTests(unittest.TestCase):
    def test_shared_target_installs_only_when_allowed(self):
        vlm = ScriptedVLM()
        coordinator = make_coordinator(vlm, allocation='independent')
        coordinator.r3_inputs = {1: {'A': .7, 'B': .3}, 2: {'A': .8, 'B': .2}}
        coordinator.run_r3_discussion()
        self.assertEqual(coordinator.Final_Bundles, {1: ('A',), 2: ('A',)})
        with self.assertRaises(ValueError):
            install_settled_bundles(BundleExecution(), coordinator.auction_result, FRONTIERS, 1)
        execution = BundleExecution()
        install_settled_bundles(execution, coordinator.auction_result, FRONTIERS, 1,
                                allow_shared_targets=True)
        self.assertEqual(execution.current(1), execution.current(2))
        self.assertTrue(execution.has_robot_pending(1) and execution.has_robot_pending(2))


class SelfReassessPromptTests(unittest.TestCase):
    def test_output_format_matches_critique_template_and_has_no_other_robot(self):
        vlm = ScriptedVLM()
        coordinator = make_coordinator(vlm, discussion_mode='self_reassess')
        prompt = form_self_reassess_prompt(1, coordinator.r2_inputs[1])
        tail = R2_Decision_Update_Prompt[R2_Decision_Update_Prompt.index('**Output Format:**'):]
        self.assertTrue(prompt.endswith(tail.format(AVAILABLE_TARGETS=['A', 'B'])))
        self.assertIn('reason of robot 1', prompt)
        self.assertNotIn('reason of robot 2', prompt)
        self.assertNotIn('REBUTTAL', prompt)


class CritiquePoolTests(unittest.TestCase):
    def test_sampling_excludes_current_episode(self):
        pool = [{'episode': 3, 'rebuttal_reason': 'same', 'recommendation': 'x'},
                {'episode': 4, 'rebuttal_reason': 'other', 'recommendation': 'y'}]
        import random
        rng = random.Random(0)
        for _ in range(20):
            self.assertEqual(sample_critique(pool, rng, ['A', 'B'], exclude_episode=3)['rebuttal_reason'], 'other')

    def test_coordinator_passes_episode_to_sampler(self):
        vlm = ScriptedVLM()
        coordinator = make_coordinator(vlm, discussion_mode='random_critique')
        coordinator.episode_id = 3
        coordinator.critique_pool = [{'episode': 3, 'rebuttal_reason': 'same', 'recommendation': 'x'},
                                     {'episode': 4, 'rebuttal_reason': 'other', 'recommendation': 'y'}]
        coordinator.run_r2_discussion([cot(0), cot(1)])
        self.assertIn('other', vlm.thinker_calls()[0]['User_Prompt3'])
        self.assertEqual(vlm.refuter_calls(), [])

    def test_empty_pool_file_is_rejected(self):
        with tempfile.NamedTemporaryFile('w', suffix='.jsonl', delete=False) as handle:
            handle.write('\n')
        with self.assertRaises(ValueError):
            load_critique_pool(handle.name)

    def test_pool_builder_reads_refuter_logs(self):
        sys.path.insert(0, str(ROOT / 'scripts'))
        import build_critique_pool
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / 'output.log'
            log.write_text(
                'INFO RefuterOutput: ' + json.dumps({'episode': 1, 'parsed': True,
                    'rebuttal_reason': 'wall', 'recommendation': 'go B'}) + '\n'
                'INFO RefuterOutput: ' + json.dumps({'episode': 2, 'parsed': False,
                    'rebuttal_reason': None, 'recommendation': None}) + '\n')
            out = Path(tmp) / 'pool.jsonl'
            self.assertEqual(build_critique_pool.main([str(log), '-o', str(out)]), 0)
            pool = load_critique_pool(out)
        self.assertEqual(pool, [{'episode': 1, 'rebuttal_reason': 'wall', 'recommendation': 'go B'}])


class DefaultCritiqueTests(unittest.TestCase):
    def test_default_logs_refuter_output_and_tags_stages(self):
        vlm = ScriptedVLM()
        coordinator = make_coordinator(vlm)
        coordinator.episode_id = 7
        with patch('src.GDP_agent.random.randint', return_value=2) as rand, \
             self.assertLogs(level='INFO') as logs:
            coordinator.run_r2_discussion([cot(0), cot(1)])
        rand.assert_called_once_with(1, 2)
        self.assertEqual([c['stage'] for c in vlm.calls], ['refuter', 'thinker'])
        record = next(json.loads(line.split('RefuterOutput: ', 1)[1])
                      for line in logs.output if 'RefuterOutput: ' in line)
        self.assertEqual((record['episode'], record['refuter'], record['parsed']), (7, 2, True))
        self.assertEqual(record['rebuttal_reason'], 'blocked by wall')
        self.assertTrue(coordinator.r3_inputs)

    def test_critique_without_required_keys_leaves_pool_empty(self):
        vlm = ScriptedVLM(refuter_reply=json.dumps({'rebuttal': {}}))
        coordinator = make_coordinator(vlm)
        with patch('src.GDP_agent.random.randint', return_value=2):
            coordinator.run_r2_discussion([cot(0), cot(1)])
        self.assertEqual(coordinator.r3_inputs, {})
        self.assertEqual(vlm.thinker_calls(), [])
        self.assertIsNone(coordinator.run_r3_discussion())


class ProtocolTests(unittest.TestCase):
    def run_protocol(self, protocol, vlm=None, **kw):
        vlm = vlm or ScriptedVLM()
        coordinator = make_coordinator(vlm, refuter_protocol=protocol, **kw)
        with patch('src.GDP_agent.random.randint', return_value=1) as rand:
            coordinator.run_r2_discussion([cot(0), cot(1)])
        return coordinator, vlm, rand

    def test_distance_picks_proposer_closest_to_disputed_frontier(self):
        # Both propose A (centroid (0, 0)); robot 2 stands on it.
        _, vlm, rand = self.run_protocol('distance', positions=((50, 0), (0, 0)))
        rand.assert_not_called()
        self.assertEqual(len(vlm.refuter_calls()), 1)
        self.assertIn('Robot: 2', vlm.refuter_calls()[0]['User_Prompt3'])

    def test_confidence_picks_highest_initial_score(self):
        _, vlm, _ = self.run_protocol('confidence', ds=(0.4, 0.9))
        self.assertIn('Robot: 2', vlm.refuter_calls()[0]['User_Prompt3'])

    def test_round_robin_rotates(self):
        vlm = ScriptedVLM()
        coordinator = make_coordinator(vlm, refuter_protocol='round_robin')
        picks = [coordinator._select_refuter(coordinator.r2_inputs) for _ in range(4)]
        self.assertEqual(picks, [1, 2, 1, 2])

    def test_symmetric_both_critique_and_both_reassess(self):
        coordinator, vlm, rand = self.run_protocol('symmetric', voting_alpha=1.0)
        rand.assert_not_called()
        self.assertEqual(len(vlm.refuter_calls()), 2)
        self.assertEqual(len(vlm.thinker_calls()), 2)
        # thinker-updated rows: 0.7*origin + 0.3*[0,1,0,0]
        self.assertAlmostEqual(coordinator.r3_inputs[1]['B'], 0.3)
        self.assertAlmostEqual(coordinator.r3_inputs[2]['B'], 0.86)

    def test_abstention_confirm_keeps_scores_and_still_allocates(self):
        reply = json.dumps({'decision': 'confirm',
                            'rebuttal': {'target': '', 'rebuttal_reason': ''},
                            'required_adjustment': {'new_target': '', 'recommendation': ''}})
        coordinator, vlm, _ = self.run_protocol('abstention', vlm=ScriptedVLM(reply), voting_alpha=1.0)
        self.assertIn('"decision": "<challenge|confirm|abstain>"', vlm.refuter_calls()[0]['User_Prompt3'])
        self.assertEqual(vlm.thinker_calls(), [])
        self.assertAlmostEqual(coordinator.r3_inputs[2]['B'], 0.8)
        self.assertIsNotNone(coordinator.run_r3_discussion())

    def test_abstention_challenge_runs_thinker(self):
        reply = json.dumps({'decision': 'challenge',
                            'rebuttal': {'target': 'A', 'rebuttal_reason': 'wall'},
                            'required_adjustment': {'new_target': 'B', 'recommendation': 'go B'}})
        _, vlm, _ = self.run_protocol('abstention', vlm=ScriptedVLM(reply))
        self.assertEqual(len(vlm.thinker_calls()), 1)

    def test_protocols_other_than_critique_mode_rejected(self):
        with self.assertRaises(ValueError):
            make_coordinator(ScriptedVLM(), refuter_protocol='symmetric', discussion_mode='none')


class VLMClientLoggingTests(unittest.TestCase):
    def test_call_record_includes_fallback_scores_stage_and_timer(self):
        from src.vlm import CogVLM2

        class Response:
            status_code = 200

            @staticmethod
            def json():
                return {'choices': [{'message': {'content': 'No, the chair is not visible.',
                                                 'scores': [0.9, 0.1], 'fallback': 'leading_space'}}]}

        client = CogVLM2('http://127.0.0.1:1')
        client.stage = 'perception'
        stage_timer.reset()
        messages = [{'role': 'user', 'content': 'q', 'return_string_probabilities': '[Yes, No]'}]
        with patch('src.vlm.requests.post', return_value=Response()), self.assertLogs(level='INFO') as logs:
            scores, content = client.create_chat_completion('m', messages)
        self.assertEqual((scores, content), ([0.9, 0.1], 'No, the chair is not visible.'))
        record = json.loads(logs.output[-1].split('VLMCall: ', 1)[1])
        self.assertEqual((record['stage'], record['kind'], record['fallback']),
                         ('perception', 'yesno', 'leading_space'))
        seconds, counts = stage_timer.snapshot()
        self.assertEqual(counts, {'lvlm_perception': 1})


def metric_record(episode, success, spl):
    from src.mr_spl import METRIC_VERSION, recompute_metrics
    record = {"metric_version": METRIC_VERSION, "path_length_unit": "m", "num_robots": 2,
              "scene_id": "sc", "episode_id": episode,
              "goal_reference": {"distance_to": "VIEW_POINTS", "success_distance_m": 0.2},
              "robots": []}
    for i in range(2):
        record["robots"].append({"robot": i + 1, "optimal_path_length_m": spl * 10 if success else 5,
            "actual_path_length_m": 10, "final_distance_to_goal_m": 0.1 if success and i == 0 else 2,
            "last_action": 0 if i == 0 else 1, "stop_called": i == 0,
            "success": int(bool(success) and i == 0)})
    record.update(recompute_metrics(record))
    return record


class SummaryScriptTests(unittest.TestCase):
    def write_log(self, lines):
        handle = tempfile.NamedTemporaryFile('w', suffix='.log', delete=False)
        handle.write('\n'.join(lines) + '\n'); handle.close()
        return handle.name

    def test_summary_navigation_js_branch_and_runtime(self):
        sys.path.insert(0, str(ROOT / 'scripts'))
        import summarize_r3_logs
        call = lambda stage, scores, text, fb=None: 'VLMCall: ' + json.dumps(
            {'stage': stage, 'kind': 'yesno', 'scores': scores, 'fallback': fb, 'text': text,
             'parsed': 'Yes' if 'Yes' in text else ('No' if 'No' in text else 'Neither'), 'latency_s': 1.0})
        lines = [
            call('perception', [0.9, 0.1], 'No'),                                   # ES: score only
            call('judgment', [0.2, 0.8], 'Yes'),                                    # warm-up decision
            'JSBranch: ' + json.dumps({'episode': 0, 'robot': 1, 'l_step': 100, 'js': 0.24, 'beta': 0.3, 'warmup': True, 'mode': 'frontier'}),
            call('judgment', [0.9, 0.1], 'No'),                                     # post warm-up
            'JSBranch: ' + json.dumps({'episode': 0, 'robot': 1, 'l_step': 200, 'js': 0.89, 'beta': 0.3, 'warmup': False, 'mode': 'frontier'}),
            'JSBranch: ' + json.dumps({'episode': 0, 'robot': 2, 'l_step': 200, 'js': 1.0, 'beta': 0.3, 'warmup': False, 'mode': 'frontier'}),
            'StageTiming: ' + json.dumps({'episode': 0, 'total_s': 100.0, 'counts': {},
                                          'stages_s': {'lvlm_perception': 40.0, 'lvlm_refuter': 5.0,
                                                       'lvlm_thinker': 5.0, 'discussion_total': 12.0,
                                                       'allocation': 1.0, 'simulation': 20.0}}),
            'EpisodeResult: ' + json.dumps(metric_record('1', 1, 0.5)),
            'Time: 00d 00h 01m 40s, num timesteps 500,',
            "BundleExecution: {'event': 'installed', 'round_id': 2, 'robot_id': 1, 'targets': ['A', 'B']}",
            "BundleExecution: {'event': 'installed', 'round_id': 2, 'robot_id': 2, 'targets': []}",
        ]
        result = summarize_r3_logs.summarize(self.write_log(lines))
        self.assertEqual(result['navigation']['MR_SR'], 1)
        self.assertEqual(result['navigation']['MR_SPL'], 0.5)
        self.assertEqual(result['yesno_by_stage']['perception']['answer_vs_argmax_disagree'], 1)
        js = result['js_branch']
        self.assertEqual((js['warmup_forced_frontier'], js['post_warmup'], js['post_warmup_judged']), (1, 2, 1))
        self.assertEqual(js['post_warmup_without_judgment_call'], 1)
        self.assertEqual(js['mode_differs_from_answer_only'], 1)    # answer No -> history, executed frontier
        self.assertNotIn('mode_differs_from_score_only', js)
        timing = result['mean_seconds_per_episode']
        self.assertEqual(timing['T_wall_clock_per_episode'], 100.0)
        self.assertEqual(timing['lvlm_discussion_refuter'], 5.0)
        self.assertEqual(timing['other_mapping_detection_planning_vis'], 28.0)
        self.assertEqual(result['discussion']['rounds_with_an_empty_bundle'], 1)

    def test_aggregate_uses_common_episodes(self):
        sys.path.insert(0, str(ROOT / 'scripts'))
        import aggregate_r3
        rec = lambda e, s, spl: 'EpisodeResult: ' + json.dumps(metric_record(e, s, spl))
        with tempfile.TemporaryDirectory() as tmp:
            paths = []
            for config, seed, lines in (('critique', 7, [rec('1', 1, .6), rec('2', 0, 0.), rec('3', 1, .4)]),
                                        ('critique', 42, [rec('1', 1, .2), rec('2', 1, .4)]),
                                        ('none', 7, [rec('2', 1, .8), rec('1', 0, 0.)])):
                path = Path(tmp) / config / 'logs' / f'seed_{seed}' / 'output.log'
                path.parent.mkdir(parents=True)
                path.write_text('\n'.join(lines) + '\n')
                paths.append(str(path))
            result = aggregate_r3.aggregate(paths)
        self.assertEqual(result['common_episodes'], 2)
        self.assertEqual(result['runs']['critique/seed_7'], {'finished': 3, 'SR': 0.5, 'SPL': 0.3})
        self.assertEqual(result['configs']['critique']['SR'], (0.75, 0.3536))
        self.assertEqual(result['configs']['none']['SPL'], (0.4, None))


class EpisodeRecordTests(unittest.TestCase):
    def test_unversioned_episode_requires_metric_version(self):
        from src.mr_spl import recompute_metrics
        with self.assertRaisesRegex(ValueError, "metric_version must be"):
            recompute_metrics({"episode_success": 0, "episode_spl": 1.0,
                               "robots": [{"success": 0}, {"success": 1}]})


class ProtocolLabelTests(unittest.TestCase):
    """Discussion records name the refuter protocol; launchers write one dir per config."""

    def test_log_records_carry_refuter_protocol(self):
        for protocol in ('random', 'distance'):
            vlm = ScriptedVLM()
            coordinator = make_coordinator(vlm, refuter_protocol=protocol)
            with self.assertLogs(level='INFO') as logs:
                coordinator.run_r2_discussion([cot(0), cot(1)])
            records = [json.loads(line.split(marker, 1)[1]) for line in logs.output
                       for marker in ('RefuterOutput: ', 'DiscussionTrigger: ') if marker in line]
            self.assertTrue(records)
            self.assertTrue(all(r['refuter_protocol'] == protocol for r in records), protocol)

    def test_launchers_write_one_dir_per_config(self):
        r3 = (ROOT / 'scripts' / 'run_r3_control.sh').read_text()
        self.assertIn('RUN_TAG="${CONFIG}"', r3)
        protocol = (ROOT / 'scripts' / 'run_protocol.sh').read_text()
        self.assertIn('OUT="./VLM_EXP/protocols/${PROTOCOL}/"', protocol)
        self.assertNotIn('table8', protocol.lower())


class LauncherFlagTests(unittest.TestCase):
    def test_every_r3_launcher_flag_is_accepted_by_arguments(self):
        import arguments
        text = (ROOT / 'scripts' / 'run_r3_control.sh').read_text()
        flags = set(re.findall(r'(?<![\w-])(--?[a-z][a-z_]*)\s', text.split('ARGS=(', 1)[1].split('\n)', 1)[0]))
        flags |= set(re.findall(r'(--[a-z_]+)\s', text.split('case "$CONFIG" in', 1)[1].split('esac', 1)[0]))
        argv = ['main.py']
        values = {'-d': 'x', '--exp_name': 'x', '--seed': '1', '--num_agents': '2', '--visualize': '2',
                  '--print_images': '1', '--num_sem_categories': '16', '--task_config': 't',
                  '--base_url': 'u', '-el': '500', '--total_num_scenes': 'auto',
                  '--discussion_mode': 'none', '--critique_pool': 'p', '--allocation': 'hungarian',
                  '--refuter_protocol': 'abstention'}
        for flag in sorted(flags):
            self.assertIn(flag, values, f'unexpected launcher flag {flag}')
            argv += [flag, values[flag]]
        with patch.object(sys, 'argv', argv):
            args = arguments.get_args()
        self.assertEqual(args.refuter_protocol, 'abstention')


if __name__ == '__main__':
    unittest.main()
