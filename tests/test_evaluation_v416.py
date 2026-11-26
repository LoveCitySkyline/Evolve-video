"""Prompt wiring/measurement invariants; mocked answers are not visual validation."""
from copy import deepcopy
import io
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from evovideo_skill import isolated_observations as iso
from evovideo_skill import verifier_prompting as prompts
from evovideo_skill.conditioning_verifier import ConditioningVideoVerifier
from evovideo_skill.criterion_grounding import PHYSICAL_JUDGE_SYSTEM
from evovideo_skill.models import VideoTask, VideoArtifact
from evovideo_skill.review_observations import wire_contract
from test_conditioning_verifier import profile
import test_evaluation_v411 as boundary_fixture
import test_evaluation_v413 as dependency_fixture
from test_physical_motion_isolation import motion, RULE, SPANS, SECRET_STORY
from test_scoped_judgment import STATE, decision


def envelope(answer):
    text = json.dumps(answer)
    return io.BytesIO(json.dumps({
        'choices': [{'message': {'content': text}}],
        'candidates': [{'content': {'parts': [{'text': text}]}}],
    }).encode())


class StablePromptIntegrationTests(unittest.TestCase):
    def test_boundary_motion_compiled_from_real_contract_preserves_local_citations(self):
        fx = boundary_fixture.BoundaryMotionTests(); fx.setUp()
        question = deepcopy(fx.question)
        iso.boundary_motion_contract(question, fx.catalog)
        plan = {'wire_protocol': iso.VERSION, 'standalone': {},
                'evidence_catalog': fx.catalog, 'isolated_observations': {
                    'questions': {'q': question}, 'target_map': {'target': 'q'}}}
        contract = iso.wire_contract(plan, {'response_protocol': iso.VERSION})
        before = deepcopy(contract)
        system, meta = prompts.compile_prompt({'output_contract': contract}, iso.SYSTEM)
        self.assertEqual(meta['observation_domains'], ['boundary_motion'])
        self.assertIn(prompts.DOMAINS['boundary_motion'], system)
        self.assertNotIn(prompts.DOMAINS['initial_setup_only'], system)
        self.assertEqual(contract, before)
        self.assertEqual(question['temporal_evidence']['sequence_refs'], {'s3:f001': 18.25})
        for refs, basis, valid in [(['s3:first'], 'visible_support', False),
                (['s3:first', 's3:f002'], 'visible_counterexample', False),
                (['s3:first', 's3:f001'], 'visible_counterexample', True),
                (['s3:first'], 'occluded', True)]:
            raw = {'facts': {'q': {'basis': basis, 'confidence': .8,
                'evidence': 'Fixture only.', 'evidence_refs': refs}}}
            if valid:
                selected = iso.select_targets(raw, plan)
                self.assertEqual(selected['facts']['target']['basis'], basis)
            else:
                with self.assertRaises(ValueError):
                    iso.select_targets(raw, plan)

    def test_method_cost_and_other_task_context_cannot_select_local_prompt_or_verdict(self):
        fx = dependency_fixture.DependencyProjectionTests(); fx.setUp()
        base = {'output_contract': wire_contract(fx.plan), 'identity_contract': fx.spec,
                'evidence_manifest': fx.manifest}
        requests = []
        for route, cost, expected in [('direct', 3, 0), ('repair_last', 4, 1)]:
            sent = iso.transport_payload({**deepcopy(base), 'method': route,
                'budget': {'calls': cost}, 'quality_gain': expected,
                'original_task': {'prompt': f'UNRELATED STORY {route}'},
                'desired_verdict': expected})
            requests.append((sent, prompts.compile_prompt(sent, iso.SYSTEM)))
        self.assertEqual(requests[0], requests[1])
        # Media from another authorized scope is NOT silently dropped to force equality.
        changed = deepcopy(requests[0][0])
        changed['evidence_manifest']['candidate_hash'] = 'different-full-video'
        self.assertNotEqual(changed, requests[0][0])
        self.assertEqual(prompts.compile_prompt(changed, iso.SYSTEM)[0], requests[0][1][0])

    def test_physical_route_reaches_both_providers_without_story_leak_or_unknown_retry(self):
        for transport in ('dashscope_video', 'gemini_video'):
            for score in (None, .25, 1):
                with self.subTest(transport=transport, score=score), TemporaryDirectory() as tmp:
                    owner = ConditioningVideoVerifier(profile(transport=transport,
                        api_key_env='V416_TEST_KEY'), tmp)
                    original_profile = deepcopy(owner.profile)
                    captured = []
                    def provider(request, **kwargs):
                        captured.append(json.loads(request.data))
                        return envelope({'criteria': {'motion_coherence': motion(score)}})
                    with patch.dict(os.environ, {'V416_TEST_KEY': 'fixture'}), \
                            patch('urllib.request.urlopen', side_effect=provider) as network:
                        parsed = owner._observe_group(Path(tmp)/'motion.json',
                            {'original_task': {'prompt': SECRET_STORY}}, [], 'physics',
                            {'motion_coherence': RULE}, SPANS)
                    self.assertEqual(network.call_count, 1)
                    self.assertEqual(parsed['motion_coherence']['score'], score)
                    self.assertEqual(owner.profile, original_profile)
                    self.assertNotIn(SECRET_STORY, json.dumps(captured))
                    audit = json.loads(next((owner.root/'requests').glob('*.json')).read_text())
                    self.assertEqual(audit['prompt_compilation']['route'], 'physical_motion')
                    self.assertEqual(audit['system'], PHYSICAL_JUDGE_SYSTEM + '\n\n' + prompts.DECISION_PROCEDURE)
                    self.assertNotIn(prompts.SPATIAL, audit['system'])
                    self.assertNotIn(prompts.DOMAINS['action_only'], audit['system'])

    def test_scoped_correction_keeps_unknown_and_caches_without_more_calls(self):
        with TemporaryDirectory() as tmp:
            owner = ConditioningVideoVerifier(profile(api_key_env='V416_TEST_KEY'), tmp)
            replies = iter([{'criteria': {'state': decision(assessment=None)}},
                            {'criteria': {'state': decision('unknown')}}])
            captured = []
            def provider(request, **kwargs):
                captured.append(json.loads(request.data))
                return envelope(next(replies))
            path = Path(tmp)/'scoped.json'
            with patch.dict(os.environ, {'V416_TEST_KEY': 'fixture'}), \
                    patch('urllib.request.urlopen', side_effect=provider) as network:
                row = owner._observe_group(path, {}, [], 'scoped', {'state': STATE}, SPANS)
                self.assertEqual(owner._observe_group(path, {}, [], 'scoped', {'state': STATE}, SPANS), row)
            self.assertEqual(network.call_count, 2)
            self.assertEqual(row['state']['status'], 'unobserved')
            self.assertIsNone(row['state']['score'])
            for wire in captured:
                self.assertIn(prompts.DECISION_PROCEDURE, wire['messages'][0]['content'])
                self.assertIn(prompts.SPATIAL, wire['messages'][0]['content'])
                payload = json.loads(wire['messages'][1]['content'][0]['text'])
                self.assertEqual(payload['output_contract']['segment_id'], 2)
                self.assertNotIn('segments', payload['output_contract']['response_shape']['criteria']['state'])
            self.assertNotIn(prompts.REPAIR, captured[0]['messages'][0]['content'])
            self.assertIn(prompts.REPAIR, captured[1]['messages'][0]['content'])
            self.assertNotIn('previous_response', payload['format_feedback'])

    def test_old_wire_and_narrow_repairs_do_not_acquire_current_decision_rules(self):
        payload = {'judgment_domain': 'physical_motion', 'output_contract': {
            'response_shape': {'criteria': {}}, 'response_protocol': 'historical-interface'}}
        system, meta = prompts.compile_prompt(payload, 'HISTORICAL PHYSICS')
        self.assertEqual(system, 'HISTORICAL PHYSICS')
        self.assertIsNone(meta['decision_procedure'])
        for mode in ('assessment_patch_only', 'missing_credit_patch'):
            payload['output_contract']['response_mode'] = mode
            system, meta = prompts.compile_prompt(payload, 'PATCH ONLY')
            self.assertNotIn(prompts.DECISION_PROCEDURE, system)
            self.assertIsNone(meta['decision_procedure'])

    def test_each_new_rule_changes_real_evaluation_cache_key_not_profile_or_artifact(self):
        with TemporaryDirectory() as tmp:
            owner = ConditioningVideoVerifier(profile(), tmp)
            task = VideoTask('unit', 'fixture', duration_seconds=18)
            artifact = VideoArtifact('v', 'unit', 'fixture', 'generation', [], [], {})
            before = deepcopy((owner.profile, task, artifact))
            digests = []
            def judge(*args):
                digests.append(args[6])
            with patch.object(owner, 'evidence', return_value=([], {'candidate_hash': 'fixed'})), \
                    patch('evovideo_skill.conditioning_verifier.evaluation_definition', return_value=({}, {}, {})), \
                    patch.object(owner, '_judge', side_effect=judge):
                owner._evaluate(task, artifact)
                for field in ('DECISION_PROCEDURE', 'SPATIAL', 'DOMAINS'):
                    value = {'boundary_motion': 'changed'} if field == 'DOMAINS' else 'changed'
                    with patch.object(prompts, field, value):
                        owner._evaluate(task, artifact)
                owner._evaluate(task, artifact)
            self.assertEqual(digests[0], digests[-1])
            self.assertEqual(len(set(digests)), 4)
            self.assertEqual((owner.profile, task, artifact), before)


if __name__ == '__main__':
    unittest.main()
