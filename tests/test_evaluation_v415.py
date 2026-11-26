"""Actual transport contracts, not assertions that a prompt guarantees visual truth."""
from copy import deepcopy
import importlib.util
import io
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from evovideo_skill import isolated_observations as iso
from evovideo_skill.conditioning_verifier import ConditioningVideoVerifier, JUDGE_SYSTEM
from evovideo_skill.verifier_prompting import compile_prompt, fingerprint, VERSION
from evovideo_skill.review_observations import wire_contract, project_response
import test_evaluation_v413 as dependency_fixture
from test_evaluation_v41 import response
from test_conditioning_verifier import profile
from test_physical_motion_isolation import motion, RULE, SPANS


class PromptInterfaceTests(unittest.TestCase):
    def setUp(self):
        self.fx = dependency_fixture.DependencyProjectionTests()
        self.fx.setUp()
        self.payload = iso.transport_payload({'output_contract': wire_contract(self.fx.plan),
            'identity_contract': self.fx.spec, 'evidence_manifest': self.fx.manifest,
            'original_task': {'prompt': 'PRIVATE_TARGET'}, 'budget': {'calls': 240},
            'quality_gain': 0.9})

    def test_generated_contract_is_single_source_and_not_mutated(self):
        original = deepcopy(self.payload)
        system, meta = compile_prompt(self.payload, iso.SYSTEM)
        self.assertEqual(self.payload, original)
        self.assertEqual(meta['route'], 'isolated_observations')
        self.assertIn('independent visual', system)
        self.assertNotIn('PRIVATE_TARGET', json.dumps(self.payload))
        self.assertNotIn('Return JSON {"criteria"', system)
        self.assertNotIn('not_visible', system)
        self.assertIn('identity_bindings', system)
        # New evidence/domain constraints can legitimately expand the prompt.
        # Check measured provenance rather than an obsolete size optimization.
        self.assertEqual(meta['system_bytes'], len(system.encode('utf-8')))
        self.assertEqual(meta['previous_system_bytes'], len(iso.SYSTEM.encode('utf-8')))

    def test_domain_rules_selected_by_contract_not_case_name(self):
        p = deepcopy(self.payload)
        p['output_contract']['observation_questions'] = {'o': {
            'observation_domain': 'initial_setup_only'}}
        system, _ = compile_prompt(p, iso.SYSTEM)
        self.assertIn('setup sentence', system)
        self.assertNotIn('attachment does not establish tension', system)
        p['output_contract']['observation_questions']['o']['observation_domain'] = 'state_attribute'
        system, _ = compile_prompt(p, iso.SYSTEM)
        self.assertIn('attachment does not establish tension', system)
        self.assertNotIn('setup sentence', system)

    def test_basis_projection_remains_one_zero_or_unknown(self):
        for basis, expected in [('visible_support', 1), ('visible_counterexample', 0),
                ('occluded', None), ('ambiguous', None), ('sampling_gap', None), ('missing_evidence', None)]:
            raw = response(self.fx.plan, basis)
            before = project_response(raw, self.fx.plan, self.fx.manifest)
            compile_prompt(self.payload, iso.SYSTEM)
            after = project_response(raw, self.fx.plan, self.fx.manifest)
            self.assertEqual(before, after)
            from test_verifier_facts import POST
            from evovideo_skill.scoped_judgment import project
            from evovideo_skill.conditioning_verifier import parse_judgment
            parsed = parse_judgment(project(after, self.fx.plan['rules'], self.fx.manifest),
                self.fx.plan['rules'], SPANS, self.fx.manifest)
            self.assertEqual(parsed[POST]['score'], expected)

    def test_historical_and_patch_interfaces_are_not_reinterpreted(self):
        for version in (iso.LEGACY_VERSION, iso.BOUNDARY_VERSION, iso.ACTOR_VERSION):
            p = deepcopy(self.payload)
            p['output_contract']['response_protocol'] = version
            text, meta = compile_prompt(p, iso.SYSTEMS[version])
            self.assertEqual(text, iso.SYSTEMS[version])
            self.assertEqual(meta['route'], 'legacy')
        p = deepcopy(self.payload)
        p['output_contract']['response_mode'] = 'missing_credit_patch'
        self.assertEqual(compile_prompt(p, 'PATCH ONLY')[0], 'PATCH ONLY')
        p['output_contract']['response_mode'] = 'assessment_patch_only'
        system, meta = compile_prompt(p, JUDGE_SYSTEM)
        self.assertEqual(meta['route'], 'assessment_patch')
        self.assertIn('only assessment_patches', system)
        self.assertIn('cannot_complete', system)
        self.assertNotIn('Return JSON {criteria:', system)

    def test_feedback_adds_no_preferred_score_or_retries(self):
        p = deepcopy(self.payload)
        p['format_feedback'] = {'mode': 'fresh_evidence_reassessment',
                                'validation_errors': ['missing field']}
        system, _ = compile_prompt(p, iso.SYSTEM)
        self.assertIn('Neither requests a better', system)
        self.assertIn('missing JSON field is not missing visual evidence', system)
        self.assertNotIn('fresh/identity reassessment', compile_prompt(self.payload, iso.SYSTEM)[0])

    def test_both_transports_preserve_media_and_contract_and_audit_actual_prompt(self):
        answer = self.fx.raw()
        for transport in ('dashscope_video', 'gemini_video'):
            with self.subTest(transport=transport), TemporaryDirectory() as tmp:
                owner = ConditioningVideoVerifier(profile(transport=transport,
                    api_key_env='PROMPT_TEST_KEY', observation_mode='isolated_attributes'), tmp)
                evidence = [('sample', {'mime': 'image/png', 'data': 'AA=='})] * 3
                before = deepcopy((self.payload, evidence, owner.profile))
                captured = []
                def provider(request, **kwargs):
                    captured.append(json.loads(request.data))
                    return io.BytesIO(json.dumps({'choices': [{'message': {'content': json.dumps(answer)}}],
                        'candidates': [{'content': {'parts': [{'text': json.dumps(answer)}]}}]}).encode())
                with patch.dict(os.environ, {'PROMPT_TEST_KEY': 'test-secret'}), \
                        patch('urllib.request.urlopen', side_effect=provider) as call:
                    result = owner.request(json.dumps(self.payload), evidence, 'contract-test')
                self.assertEqual(result, answer)
                self.assertEqual(call.call_count, 1)
                self.assertEqual((self.payload, evidence, owner.profile), before)
                wire = captured[0]
                if transport == 'dashscope_video':
                    system = wire['messages'][0]['content']
                    blocks = wire['messages'][1]['content']
                    sent = json.loads(blocks[0]['text'])
                    self.assertEqual(len([b for b in blocks if b['type'] == 'image_url']), 3)
                else:
                    system = wire['system_instruction']['parts'][0]['text']
                    blocks = wire['contents'][0]['parts']
                    sent = json.loads(blocks[0]['text'])
                    self.assertEqual(len([b for b in blocks if 'inline_data' in b]), 3)
                self.assertEqual(sent, self.payload)
                audit = json.loads(next((owner.root/'requests').glob('*.json')).read_text())
                self.assertEqual(audit['system'], system)
                self.assertEqual(audit['prompt_compilation']['protocol'], VERSION)
                self.assertEqual(audit['prompt_compilation']['route'], 'isolated_observations')
                self.assertNotIn('test-secret', json.dumps(audit))

    def test_fingerprint_covers_prompt_text(self):
        old = fingerprint()
        with patch('evovideo_skill.verifier_prompting.COMMON', 'changed'):
            self.assertNotEqual(old, fingerprint())

    def test_full_response_shape_includes_all_validator_assessments(self):
        for kind in ('physical-motion-v1', 'required-action-v1', 'categorical-action-v2', 'state-equality-v1'):
            rules = {'metric': {**RULE, 'judgment_contract': kind}}
            row = motion(1)
            assessment = {'outcome': 'satisfied' if kind == 'state-equality-v1' else 'complete'}
            if kind == 'required-action-v1':
                assessment.update(matched=['source action'], unmet=[])
            if kind != 'physical-motion-v1':
                row['assessment'] = deepcopy(assessment)
                for segment in row['segments']:
                    segment['assessment'] = deepcopy(assessment)
            with self.subTest(kind=kind), TemporaryDirectory() as tmp:
                owner = ConditioningVideoVerifier(profile(), tmp)
                with patch.object(owner, 'request', return_value={'criteria': {'metric': row}}) as call:
                    owner._observe_legacy_group(Path(tmp)/'group.json', {'criteria': rules}, [], 'shape', rules, SPANS)
                self.assertEqual(call.call_count, 1)
                contract = json.loads(call.call_args.args[0])['output_contract']
                fields = set(contract['grounding_fields']['metric']['assessment']['required_fields'])
                shape = contract['response_shape']['criteria']['metric']
                self.assertEqual(set(shape['assessment']), fields)
                self.assertTrue(all(set(s['assessment']) == fields for s in shape['segments']))

    def test_full_prompt_keeps_review_extension_and_is_shorter(self):
        p = {'criteria': {'appearance': {}}, 'output_contract': {'response_shape': {'criteria': {'appearance': {}}}}}
        text, meta = compile_prompt(p, JUDGE_SYSTEM, 'REVIEW_ATOMIC_CONTRACT')
        self.assertEqual(meta['route'], 'full_video_criteria')
        self.assertIn('REVIEW_ATOMIC_CONTRACT', text)
        self.assertLess(meta['system_bytes'], len(JUDGE_SYSTEM.encode()))

    def test_offline_audit_never_calls_provider_or_modifies_records(self):
        spec = importlib.util.spec_from_file_location('prompt_audit', Path(__file__).parents[1]/'scripts/audit_verifier_prompts.py')
        module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
        with TemporaryDirectory() as tmp:
            p = Path(tmp)/'verifier/final/requests/fixture.json'
            p.parent.mkdir(parents=True)
            p.write_text(json.dumps({'system': iso.SYSTEM, 'prompt': self.payload}))
            before = p.read_bytes()
            with patch('urllib.request.urlopen', side_effect=AssertionError('no API')):
                result = module.audit(tmp)
            self.assertEqual(result['request_count'], 1)
            self.assertEqual(result['routes'], {'isolated_observations': 1})
            self.assertEqual(p.read_bytes(), before)
            self.assertEqual(result['model_calls'], 0)


if __name__ == '__main__':
    unittest.main()
