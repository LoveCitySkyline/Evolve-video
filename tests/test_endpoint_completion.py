"""Prompt and cache regressions; these tests do not establish visual accuracy."""
from copy import deepcopy
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from evovideo_skill import verifier_prompting as prompts
from evovideo_skill.conditioning_verifier import ConditioningVideoVerifier
from evovideo_skill.review_observations import wire_contract
from evovideo_skill.isolated_observations import transport_payload, SYSTEM
import test_evaluation_v41 as isolation_fixture
from test_evaluation_v41 import response
from test_evaluation_v416 import envelope
from test_conditioning_verifier import profile
from test_story_generation import task
from evovideo_skill.story_generation import shot_prompt, COMPLETION


class EndpointCompletionTests(unittest.TestCase):
    def setUp(self):
        self.fx = isolation_fixture.ObservationIsolationTests(); self.fx.setUp()

    def test_actual_wire_has_endpoint_guidance_without_new_response_or_budget_fields(self):
        # Positive, negative and unknown observations all use one unchanged wire schema.
        for basis, expected in [('visible_support', 1), ('visible_counterexample', 0),
                                ('occluded', None)]:
            with self.subTest(basis=basis), TemporaryDirectory() as tmp:
                owner = ConditioningVideoVerifier(profile(api_key_env='ENDPOINT_TEST_KEY',
                    repeats=1, observation_mode='isolated_attributes'), tmp)
                original = deepcopy(owner.profile)
                sent = []
                def provider(req, **kwargs):
                    sent.append(json.loads(req.data))
                    return envelope(response(self.fx.plan, basis))
                with patch.dict(os.environ, {'ENDPOINT_TEST_KEY': 'fixture'}), \
                     patch('urllib.request.urlopen', side_effect=provider) as network:
                    parsed = owner._observe_group(Path(tmp)/'one.json', {
                        'original_task': self.fx.public,
                        'evidence_manifest': self.fx.manifest}, [], 'endpoint',
                        self.fx.rules, self.fx.manifest['windows'])
                from test_verifier_facts import POST
                self.assertEqual(parsed[POST]['score'], expected)
                self.assertEqual(network.call_count, 1)
                self.assertEqual(owner.profile, original)
                self.assertIn(prompts.ENDPOINT, sent[0]['messages'][0]['content'])
                payload = json.loads(sent[0]['messages'][1]['content'][0]['text'])
                self.assertEqual(payload['output_contract']['response_shape'],
                                 wire_contract(self.fx.plan)['response_shape'])

    def test_prompt_does_not_depend_on_arm_cost_or_previous_verdict(self):
        base = {'output_contract': wire_contract(self.fx.plan), 'evidence_manifest': self.fx.manifest}
        compiled = []
        for arm, score in [('direct', 1), ('carry', 0)]:
            p = transport_payload({**base, 'method': arm, 'previous_score': score, 'cost': 3})
            compiled.append(prompts.compile_prompt(p, SYSTEM))
        self.assertEqual(compiled[0], compiled[1])
        before = deepcopy(base)
        prompts.compile_prompt(base, SYSTEM)
        self.assertEqual(base, before)

    def test_no_endpoint_story_requirement_leaks_into_physics_or_historical_repair(self):
        cases = [({'judgment_domain': 'physical_motion', 'output_contract': {
                    'response_shape': {'criteria': {}}}}, 'physics'),
                 ({'output_contract': {'response_protocol': 'historical',
                    'response_shape': {'facts': {}}}}, 'historical'),
                 ({'output_contract': {'response_mode': 'assessment_patch_only',
                    'response_shape': {'assessment_patches': {}}}}, 'patch')]
        for payload, fallback in cases:
            self.assertNotIn(prompts.ENDPOINT, prompts.compile_prompt(payload, fallback)[0])

    def test_endpoint_wording_invalidates_prompt_fingerprint(self):
        before = prompts.fingerprint()
        with patch.object(prompts, 'ENDPOINT', 'different endpoint instruction'):
            self.assertNotEqual(prompts.fingerprint(), before)

    def test_library_current_action_remains_exact_and_prior_handover_not_replayed(self):
        t = task('library_stamp'); before = deepcopy(t)
        rule = t.metadata['story_contract']['shots'][2]
        prompt, audit = shot_prompt(t, 2)
        for e in rule['events']:
            self.assertIn(e['description'], prompt)
        self.assertIn(COMPLETION, prompt)
        self.assertNotIn(t.metadata['story_contract']['shots'][1]['events'][0]['description'], prompt)
        self.assertEqual(audit['preconditions'], rule['preconditions'])
        self.assertEqual(audit['postconditions'], rule['postconditions'])
        self.assertEqual(t, before)

    def test_deadline_matches_actual_requested_duration_without_rewriting_contract(self):
        t = task('library_stamp'); before = deepcopy(t)
        default, audit = shot_prompt(t, 2)
        self.assertIn('Requested clip duration: 6 seconds.', default)
        explicit, audit = shot_prompt(t, 2, duration_seconds=8)
        self.assertIn('Requested clip duration: 8 seconds.', explicit)
        self.assertNotIn('Requested clip duration: 6 seconds.', explicit)
        self.assertEqual(audit['requested_duration_seconds'], 8)
        self.assertEqual(t, before)


if __name__ == '__main__':
    unittest.main()
