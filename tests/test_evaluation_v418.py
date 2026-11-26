"""Immutable scoped measurements; provider calls are always test doubles."""
from copy import deepcopy
import json
from pathlib import Path
import subprocess
import unittest
from unittest.mock import patch

from evovideo_skill.conditioning_verifier import VerifierFormatError, unresolved_response
from evovideo_skill import scoped_evaluation_cache as cache
from evovideo_skill.verifier_review import review_group
from test_evaluation_v417 import LocalMeasurementReuseTests, RealMediaReuseTests
from test_evaluation_v41 import response
from test_verifier_facts import POST
from test_verifier_review import atomic


class ImmutableMeasurementTests(LocalMeasurementReuseTests):
    def test_format_failure_is_terminal_not_retried_for_another_candidate(self):
        with patch.object(self.owner, '_request_observation', return_value={}) as request:
            failures = []
            for name, payload in [('a', self.payload), ('b', self.other_candidate())]:
                with self.assertRaises(VerifierFormatError) as caught:
                    self.run_group(name, payload)
                failures.append(caught.exception)
        self.assertEqual(request.call_count, 2)  # first pass + original bounded correction only
        rows = [unresolved_response(self.fx.rules, self.fx.manifest['windows'], f) for f in failures]
        self.assertEqual(rows[0][POST]['scoped_measurement_id'], rows[1][POST]['scoped_measurement_id'])
        self.assertIsNone(rows[1][POST]['score'])
        self.assertEqual(rows[1][POST]['processing_status'], 'invalid_response')
        self.assertEqual(rows[1][POST]['evaluation_reuse']['outcome'], 'format_failure')

    def test_terminal_failure_retains_valid_sibling_and_invalidates_on_changed_media(self):
        # The failure envelope carries validated siblings, never an invented zero.
        with patch.object(self.owner, '_request_observation', return_value=response(self.fx.plan)):
            valid = self.run_group('fixture')
        fresh = deepcopy(self.payload); fresh['original_task']['prompt'] = 'independent fixture'
        error = VerifierFormatError('bounded format correction exhausted')
        error.valid_observations = {POST: valid[POST]}
        with patch.object(self.owner, '_observe_group_uncached', side_effect=error) as request:
            for name in ('a', 'b'):
                with self.assertRaises(VerifierFormatError) as caught:
                    self.run_group(name, fresh)
                self.assertEqual(caught.exception.valid_observations[POST]['score'], valid[POST]['score'])
            self.assertEqual(request.call_count, 1)
            changed = deepcopy(self.media); changed[-1][1]['data'] = 'bmV3'
            with self.assertRaises(VerifierFormatError):
                self.run_group('c', fresh, changed)
            self.assertEqual(request.call_count, 2)

    def test_key_audit_distinguishes_source_provenance_from_actual_evidence(self):
        with patch.object(self.owner, '_request_observation', return_value=response(self.fx.plan)):
            self.run_group('a'); self.run_group('b', self.other_candidate())
        audits = [json.loads((self.owner.root/'judgments'/n/'group.measurement-key.json').read_text())
                  for n in ('a', 'b')]
        self.assertNotEqual(audits[0]['candidate_hash'], audits[1]['candidate_hash'])
        self.assertEqual(audits[0]['key'], audits[1]['key'])
        self.assertEqual(audits[0]['media'], audits[1]['media'])

    def test_returned_processing_abstention_and_valid_sibling_are_immutable(self):
        with patch.object(self.owner, '_request_observation', return_value=response(self.fx.plan)):
            valid = self.run_group('fixture')
        for status in ('invalid_response', 'score_unresolved'):
            p = deepcopy(self.payload); p['original_task']['prompt'] = status
            rows = unresolved_response(self.fx.rules, self.fx.manifest['windows'], ValueError('abstain'))
            for row in rows.values():
                row.update(processing_status=status, observation_source='model_credit_abstention')
            rows[POST] = valid[POST]
            with patch.object(self.owner, '_observe_group_uncached', return_value=rows) as request:
                before = self.run_group(status + '-a', p)
                after = self.run_group(status + '-b', p)
            self.assertEqual(request.call_count, 1)
            self.assertEqual(after[POST]['score'], valid[POST]['score'])
            for n in set(rows) - {POST}:
                self.assertIsNone(after[n]['score'])
                self.assertEqual(after[n]['processing_status'], status)
                self.assertEqual(after[n]['scoped_measurement_id'], before[n]['scoped_measurement_id'])
                self.assertEqual(after[n]['evaluation_reuse']['outcome'], 'processing_unavailable')

    def test_processing_abstention_with_a_numeric_score_fails_closed(self):
        rows = unresolved_response(self.fx.rules, self.fx.manifest['windows'], ValueError('abstain'))
        rows[POST]['score'] = 0
        with patch.object(self.owner, '_observe_group_uncached', return_value=rows):
            with self.assertRaisesRegex(ValueError, 'inferred quality score'):
                self.run_group('bad-envelope')
        self.assertFalse(list(self.owner.root.glob('scoped_measurements/**/entry.json')))


class ImmutableReviewTests(RealMediaReuseTests):
    def initial_pair(self):
        unknown = atomic('unknown', 'uncertain'); unknown.pop('atomic_checks')
        with patch.object(self.owner, '_request_observation', return_value={'criteria': {'x': unknown}}):
            return [self.local(a, n) for a, n in zip(self.artifacts, ('a', 'b'))]

    def test_unscheduled_unknown_cannot_turn_into_another_candidate_retry(self):
        (a, am), (b, bm) = self.initial_pair()
        with patch.object(type(self.owner), '_request_observation', side_effect=AssertionError('no paid review')):
            one = review_group(self.owner, self.task, self.artifacts[0], {}, self.rules,
                {'x': [a['x']]}, self.owner.root/'judgments/a', 'scope-0', 'a', am['candidate_hash'],
                [{'component': ['x'], 'action': 'abstain', 'reason': 'component_limit'}])
            rows = {'x': [b['x']]}
            two = review_group(self.owner, self.task, self.artifacts[1], {}, self.rules,
                rows, self.owner.root/'judgments/b', 'scope-0', 'b', bm['candidate_hash'],
                [{'component': ['x'], 'action': 'review'}])
        self.assertEqual(one['x']['abstention_kind'], 'review_not_scheduled')
        self.assertEqual(two['x']['abstention_kind'], 'review_not_scheduled')
        self.assertIsNone(rows['x'][0]['score'])
        self.assertEqual(two['x']['cache_reuse']['additional_model_calls'], 0)
        self.assertFalse((self.owner.root.parent/'auto_review_budget.json').exists())

    def test_budget_exhaustion_is_terminal_and_ledger_is_not_reset(self):
        (a, am), (b, bm) = self.initial_pair()
        from evovideo_skill.verifier_review import ReviewBudgetExhausted, ReviewLedger
        with patch.object(ReviewLedger, 'reserve', side_effect=ReviewBudgetExhausted('run cap')) as reserve:
            for n, artifact, row, m in zip(('a', 'b'), self.artifacts, (a, b), (am, bm)):
                rows = {'x': [row['x']]}
                audit = review_group(self.owner, self.task, artifact, {}, self.rules, rows,
                    self.owner.root/'judgments'/n, 'scope-0', n, m['candidate_hash'])
                self.assertIsNone(rows['x'][0]['score'])
                self.assertEqual(audit['x']['abstention_kind'], 'budget_exhausted')
        self.assertEqual(reserve.call_count, 1)

    def test_detailed_sample_pixels_are_not_changed_by_lossy_intermediate(self):
        source = self.root/'detailed.mp4'
        subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-y', '-f', 'lavfi', '-i',
            'testsrc2=s=160x96:r=8:d=4', '-c:v', 'libx264', '-crf', '0', str(source)],
            check=True, capture_output=True)
        span = {'segment_id': 0, 'start_seconds': 0, 'end_seconds': 2}
        sample = self.owner.media(source, 'video', span=span)
        sampled = self.owner.root/'media'/sample['window_metadata']['sampled_media_file']
        def decoded(path, vf=None):
            cmd = ['ffmpeg', '-nostdin', '-v', 'error', '-i', str(path)]
            if vf:
                cmd += ['-vf', vf]
            return subprocess.run(cmd+['-an', '-pix_fmt', 'yuv420p', '-f', 'rawvideo', '-'],
                                  capture_output=True, check=True).stdout
        original_pixels = decoded(source, 'trim=start=0:end=2,setpts=PTS-STARTPTS,fps=4,scale=160:-2')
        self.assertEqual(decoded(sampled), original_pixels)
        # The old CRF20 intermediary really did alter the delivered pixels.
        lossy = self.root/'old-lossy.mp4'
        subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-y', '-i', str(sampled),
                        '-c:v', 'libx264', '-crf', '20', str(lossy)], check=True, capture_output=True)
        self.assertNotEqual(decoded(lossy), original_pixels)

    def test_equal_source_files_do_not_authorize_reuse_when_rendered_pixels_differ(self):
        # Same lineage is not enough: judge the actual rendered artifact.
        changed = self.root/'rendered-changed.mp4'
        subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-y', '-i',
            self.artifacts[0].metadata['local_video_path'], '-vf',
            'drawbox=x=0:y=0:w=iw:h=ih:color=white:t=fill:enable=lt(t\\,2)',
            '-c:v', 'libx264', '-crf', '0', str(changed)], check=True, capture_output=True)
        artifact = deepcopy(self.artifacts[0]); artifact.metadata['local_video_path'] = str(changed)
        artifact.metadata['concat_sources'] = self.artifacts[0].metadata.get('concat_sources', [])
        unknown = atomic('unknown', 'uncertain'); unknown.pop('atomic_checks')
        with patch.object(self.owner, '_request_observation', return_value={'criteria': {'x': unknown}}) as request:
            self.local(self.artifacts[0], 'original'); self.local(artifact, 'different-pixels')
        self.assertEqual(request.call_count, 2)


if __name__ == '__main__':
    unittest.main()
