"""Scope reuse: actual media preparation, validation, concurrency and budgets."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import base64
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from evovideo_skill.conditioning_verifier import ConditioningVideoVerifier, windows
from evovideo_skill.models import VideoTask, VideoArtifact
from evovideo_skill.research_subgraphs import stable_hash
from evovideo_skill import scoped_evaluation_cache as cache
from evovideo_skill.verifier_review import review_group
from test_conditioning_verifier import profile, observed
from test_owned_observations import load_script
import test_evaluation_v41 as isolation_fixture
from test_evaluation_v41 import response
from test_verifier_facts import POST, EVENT
from test_verifier_review import atomic


class LocalMeasurementReuseTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.owner = ConditioningVideoVerifier(profile(repeats=1,
            observation_mode='isolated_attributes'), Path(self.tmp.name)/'final')
        self.fx = isolation_fixture.ObservationIsolationTests(); self.fx.setUp()
        self.payload = {'original_task': self.fx.public, 'criteria': self.fx.rules,
            'evidence_manifest': {**self.fx.manifest, 'candidate_hash': 'whole-A'}}
        labels = ['first', 'last', 'sample0', 'sample1', 'previous', 'reference']
        self.media = [(label, {'mime': 'image/png', 'data': base64.b64encode(label.encode()).decode()})
                      for label in labels]

    def run_group(self, name, payload=None, media=None, rules=None, owner=None):
        owner = owner or self.owner
        return owner._observe_group(owner.root/'judgments'/name/'group.json',
            payload or self.payload, media or self.media, name, rules or self.fx.rules,
            self.fx.manifest['windows'])

    def other_candidate(self):
        p = deepcopy(self.payload)
        p['evidence_manifest'].update(candidate_hash='whole-B', candidate_duration_seconds=18.2)
        view = p['evidence_manifest']['evaluation_view']
        view.update(sampled_media_file='different-container.mp4', sampled_media_hash='different')
        for frame in view['boundary_frames']:
            frame.update(candidate_source_hash='whole-B', media_file='new-boundary.png')
        return p

    def test_changed_whole_candidate_reuses_negative_and_unknown_without_new_request(self):
        for basis, score in [('visible_counterexample', 0), ('occluded', None)]:
            with self.subTest(basis=basis):
                owner = ConditioningVideoVerifier(self.owner.profile, self.owner.root/basis)
                with patch.object(owner, '_request_observation', return_value=response(self.fx.plan, basis)) as call:
                    before = self.run_group('a', owner=owner)
                    after = self.run_group('b', self.other_candidate(), owner=owner)
                self.assertEqual(call.call_count, 1)
                self.assertEqual(after[POST]['score'], score)
                self.assertEqual(after[POST]['scoped_measurement_id'], before[POST]['scoped_measurement_id'])
                self.assertFalse(after[POST]['evaluation_reuse']['independent_observation'])
                self.assertEqual(before[POST]['observation_provenance'], after[POST]['observation_provenance'])

    def test_evidence_reference_identity_contract_profile_and_previous_boundary_invalidate(self):
        raw = response(self.fx.plan)
        with patch.object(self.owner, '_request_observation', return_value=raw) as call:
            self.run_group('initial')
            changes = []
            for label in ('sample0', 'reference', 'previous', 'first'):
                media = deepcopy(self.media)
                next(m for name, m in media if name == label)['data'] = base64.b64encode(b'changed').decode()
                changes.append((self.payload, media, self.fx.rules))
            p = deepcopy(self.payload)
            p['original_task']['prompt'] = 'source identity changed'
            changes.append((p, self.media, self.fx.rules))
            rules = deepcopy(self.fx.rules); rules[POST]['threshold'] = .99
            changes.append((self.payload, self.media, rules))
            p = deepcopy(self.payload)
            p['evidence_manifest']['evaluation_view']['sampled_frames'][1]['source_timestamp_seconds'] = 12.3
            changes.append((p, self.media, self.fx.rules))
            for i, (p, media, rules) in enumerate(changes):
                self.run_group(f'change-{i}', p, media, rules)
                self.assertEqual(call.call_count, i + 2)
            self.owner.profile['model'] = self.owner.model = 'different-verifier'
            self.run_group('model')
            self.assertEqual(call.call_count, len(changes) + 2)

    def test_global_and_repeat_measurements_are_never_merged(self):
        with patch.object(self.owner, '_observe_group_uncached', return_value={}) as call:
            for i in range(2):
                self.run_group(f'global-{i}', rules={'global': {}})
            self.owner.profile['repeats'] = 2
            for i in range(2):
                self.run_group(f'repeated-{i}')
        self.assertEqual(call.call_count, 4)
        self.assertFalse((self.owner.root/'scoped_measurements').exists())

    def test_prompt_and_phase_do_not_share_measurements(self):
        with patch.object(self.owner, '_request_observation', return_value=response(self.fx.plan)) as call:
            self.run_group('original')
            with patch('evovideo_skill.verifier_prompting.fingerprint', return_value='changed'):
                self.run_group('new-prompt')
            self.assertEqual(call.call_count, 2)
        runtime = ConditioningVideoVerifier(self.owner.profile, self.owner.root.parent/'runtime')
        with patch.object(runtime, '_request_observation', return_value=response(self.fx.plan)) as call:
            self.run_group('runtime', owner=runtime)
        self.assertEqual(call.call_count, 1)

    def test_transport_failure_does_not_publish_and_corruption_fails_closed(self):
        from evovideo_skill.api_tools import VideoApiError
        with patch.object(self.owner, '_request_observation', side_effect=VideoApiError('offline')):
            with self.assertRaises(VideoApiError):
                self.run_group('failed')
        self.assertEqual(list(self.owner.root.glob('scoped_measurements/**/entry.json')), [])
        with patch.object(self.owner, '_request_observation', return_value=response(self.fx.plan)) as call:
            self.run_group('recover')
            entry = next(self.owner.root.glob('scoped_measurements/**/entry.json'))
            data = json.loads(entry.read_text()); data['value']['rows'][POST]['score'] = .4
            entry.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, 'integrity failure'):
                self.run_group('corrupt', self.other_candidate())
        self.assertEqual(call.call_count, 1)

    def test_two_concurrent_candidates_observe_the_shared_group_once(self):
        with patch.object(self.owner, '_request_observation', return_value=response(self.fx.plan)) as call:
            with ThreadPoolExecutor(max_workers=2) as pool:
                a = pool.submit(self.run_group, 'candidate-a')
                b = pool.submit(self.run_group, 'candidate-b', self.other_candidate())
                results = [a.result(), b.result()]
        self.assertEqual(call.call_count, 1)
        self.assertEqual(results[0][EVENT]['score'], results[1][EVENT]['score'])
        self.assertEqual(sum('evaluation_reuse' in r[POST] for r in results), 1)

    def test_diagnostic_counts_reuse_once_for_shared_judgment_paths(self):
        root = self.owner.root
        (root/'observations').mkdir(parents=True)
        for identifier in ('a', 'b'):
            row = {'source': {'evaluation_id': identifier, 'task_id': 'fixture'},
                'evaluation': {'evaluation_status': 'needs_review', 'verification_metadata': {
                    'judgment_path': 'same/judgment', 'scoped_evaluation_reuse': {
                        'initial_groups_reused': 2, 'review_components_reused': 1}}}}
            (root/'observations'/f'{identifier}.json').write_text(json.dumps(row))
        report = load_script('diagnose_verifier_batch').diagnose(root)
        self.assertEqual(report['saved_records'], 2)
        self.assertEqual(report['unique_judgments'], 1)
        self.assertEqual(report['scoped_evaluation_reuse']['initial_groups_reused'], 2)
        self.assertEqual(report['scoped_evaluation_reuse']['review_components_reused'], 1)
        self.assertEqual(report['scoped_evaluation_reuse']['independent_observations_on_hits'], 0)


@unittest.skipUnless(shutil.which('ffmpeg') and shutil.which('ffprobe'), 'requires ffmpeg')
class RealMediaReuseTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.owner = ConditioningVideoVerifier(profile(repeats=1, fps=4, max_width=160,
            auto_review={'enabled': True, 'confirmations': 1, 'commit_policy': 'validated_snapshot',
                         'fps': 8, 'max_width': 160}), self.root/'verifier'/'final')
        self.task = VideoTask('fixture', 'object on tray', duration_seconds=4,
            metadata={'h3_shots': [{'duration_seconds': 2}, {'duration_seconds': 2}],
                      'evaluation': {'x': {'description': 'object on tray', 'story_shot_index': 0,
                          'temporal_grounding': 'original-timestamps-v1',
                          'judgment_contract': 'state-equality-v1'}}})
        self.rules = self.task.metadata['evaluation']
        self.artifacts = []
        for i, tail in enumerate(('blue', 'green')):
            path = self.root/f'candidate-{i}.mkv'
            subprocess.run(['ffmpeg', '-v', 'error', '-y', '-f', 'lavfi', '-i',
                'color=red:s=160x96:r=8:d=2', '-f', 'lavfi', '-i', f'color={tail}:s=160x96:r=8:d=2',
                '-filter_complex', '[0:v][1:v]concat=n=2:v=1:a=0', '-c:v', 'ffv1', str(path)],
                capture_output=True, check=True)
            # media() requires video-stream duration; MP4 provides it reliably.
            mp4 = self.root/f'candidate-{i}.mp4'
            subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', str(path), '-c:v', 'libx264',
                '-crf', '0', '-g', '1', str(mp4)], capture_output=True, check=True)
            self.artifacts.append(VideoArtifact(str(i), 'fixture', 'fixture', 'generation', [], [],
                                               {'local_video_path': str(mp4)}))

    def local(self, artifact, name):
        evidence, manifest = self.owner.evidence(self.task, artifact)
        media, local = self.owner.group_evidence(evidence, manifest, self.rules)
        rows = self.owner._observe_group(self.owner.root/'judgments'/name/'group.json',
            {'original_task': {}, 'criteria': self.rules, 'evidence_manifest': local},
            media, name, self.rules, manifest['windows'])
        return rows, manifest

    def test_real_prefix_reused_but_changed_suffix_native_signature_differs(self):
        answer = atomic('unknown', 'uncertain'); answer.pop('atomic_checks')
        with patch.object(self.owner, '_request_observation', return_value={'criteria': {'x': answer}}) as call:
            a, am = self.local(self.artifacts[0], 'a')
            b, bm = self.local(self.artifacts[1], 'b')
        self.assertEqual(call.call_count, 1)
        self.assertNotEqual(am['candidate_hash'], bm['candidate_hash'])
        self.assertEqual(a['x']['scoped_measurement_id'], b['x']['scoped_measurement_id'])
        spans = windows(self.task)
        signatures = [cache.native_scope(self.owner, artifact, self.rules, spans, m['candidate_hash'])
                      for artifact, m in zip(self.artifacts, (am, bm))]
        self.assertEqual(signatures[0], signatures[1])
        last = {'x': {**self.rules['x'], 'story_shot_index': 1}}
        changed = [cache.native_scope(self.owner, artifact, last, spans, m['candidate_hash'])
                   for artifact, m in zip(self.artifacts, (am, bm))]
        self.assertNotEqual(changed[0], changed[1])

    def test_full_evaluation_reuses_local_unknown_and_reassesses_global_quality(self):
        self.owner.profile['auto_review']['enabled'] = False
        requests = []
        def answer(prompt, media, operation):
            payload = json.loads(prompt)
            scoped = payload['evidence_manifest']['evaluation_view']['kind'] == 'fixed_window_clip'
            requests.append('local' if scoped else 'global')
            if scoped:
                row = atomic('unknown', 'uncertain'); row.pop('atomic_checks')
                return {'criteria': {n: deepcopy(row) for n in payload['criteria']}}
            return {'criteria': {n: observed(.8, 2) for n in payload['criteria']}}
        with patch.object(self.owner, '_request_observation', side_effect=answer):
            first = self.owner.evaluate(self.task, self.artifacts[0])
            initial_globals = requests.count('global')
            second = self.owner.evaluate(self.task, self.artifacts[1])
            self.assertEqual(requests.count('local'), 1)
            self.assertEqual(requests.count('global'), 2 * initial_globals)
            self.assertGreater(initial_globals, 0)
            self.assertEqual(second, self.owner.evaluate(self.task, self.artifacts[1]))
        for result in (first, second):
            self.assertEqual(result['evaluation_status'], 'needs_review')
            self.assertNotIn('x', result['criterion_scores'])
            self.assertIsNone(result['criterion_observations']['x'][0]['score'])
        self.assertEqual(second['verification_metadata']['scoped_evaluation_reuse']['initial_groups_reused'], 1)

    def test_review_snapshot_reused_without_charging_or_resetting_ledger(self):
        answer = atomic('unknown', 'uncertain'); answer.pop('atomic_checks')
        with patch.object(self.owner, '_request_observation', return_value={'criteria': {'x': answer}}):
            a, am = self.local(self.artifacts[0], 'a')
            b, bm = self.local(self.artifacts[1], 'b')
        rows = {'x': [a['x']]}
        schedule = [{'component': ['x'], 'action': 'abstain', 'reason': 'component_limit'}]
        with patch.object(ConditioningVideoVerifier, '_request_observation',
                return_value={'criteria': {'x': atomic()}}) as call:
            # This independent session tests a skipped review; V41.8 freezes that
            # disposition, so it must not seed the session testing a committed one.
            skipped_owner = ConditioningVideoVerifier(self.owner.profile, self.root/'skipped'/'final')
            skipped = review_group(skipped_owner, self.task, self.artifacts[1], {}, self.rules,
                {'x': [b['x']]}, self.owner.root/'judgments/skipped', 'scope-0', 'skipped',
                bm['candidate_hash'], schedule)
            self.assertEqual(skipped['x']['abstention_kind'], 'review_not_scheduled')
            self.assertEqual(call.call_count, 0)
            audit = review_group(self.owner, self.task, self.artifacts[0], {}, self.rules, rows,
                self.owner.root/'judgments/a', 'scope-0', 'a', am['candidate_hash'])
            ledger = self.owner.root.parent/'auto_review_budget.json'
            self.assertTrue(ledger.exists())
            before = ledger.read_bytes()
            reused = {'x': [b['x']]}
            other = review_group(self.owner, self.task, self.artifacts[1], {}, self.rules, reused,
                self.owner.root/'judgments/b', 'scope-0', 'b', bm['candidate_hash'], schedule)
        self.assertEqual(call.call_count, 1)
        self.assertTrue(audit['x']['snapshot_commit']['committed'])
        self.assertEqual(reused['x'][0]['score'], 0)
        self.assertEqual(other['x']['cache_reuse']['additional_model_calls'], 0)
        self.assertEqual(schedule[0]['effective_action'], 'reuse_evidence')
        self.assertEqual(schedule[0]['action'], 'abstain')  # No new assessment authorized.
        self.assertEqual(ledger.read_bytes(), before)
        self.assertEqual(cache.summary(self.owner.root/'judgments/b')['review_components_reused'], 1)

    def test_valid_unknown_review_snapshot_is_reused_as_unknown(self):
        unknown = atomic('unknown', 'uncertain')
        initial = deepcopy(unknown); initial.pop('atomic_checks')
        with patch.object(self.owner, '_request_observation', return_value={'criteria': {'x': initial}}):
            a, am = self.local(self.artifacts[0], 'a')
            b, bm = self.local(self.artifacts[1], 'b')
        with patch.object(ConditioningVideoVerifier, '_request_observation',
                return_value={'criteria': {'x': unknown}}) as call:
            for name, artifact, row, manifest in zip(('a', 'b'), self.artifacts, (a, b), (am, bm)):
                rows = {'x': [row['x']]}
                audit = review_group(self.owner, self.task, artifact, {}, self.rules, rows,
                    self.owner.root/'judgments'/name, 'scope-0', name, manifest['candidate_hash'])
                self.assertTrue(audit['x']['snapshot_commit']['committed'])
                self.assertIsNone(rows['x'][0]['score'])
        self.assertEqual(call.call_count, 1)
        self.assertIn('cache_reuse', audit['x'])

    def test_changed_native_frame_between_initial_samples_forces_new_review(self):
        source = Path(self.artifacts[0].metadata['local_video_path'])
        changed = self.root/'hidden-between-samples.mp4'
        subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', str(source), '-vf',
            'drawbox=x=0:y=0:w=iw:h=ih:color=white:t=fill:enable=eq(n\\,1)',
            '-c:v', 'libx264', '-crf', '0', '-g', '1', str(changed)], capture_output=True, check=True)
        artifact = deepcopy(self.artifacts[0]); artifact.metadata['local_video_path'] = str(changed)
        unknown = atomic('unknown', 'uncertain'); unknown.pop('atomic_checks')
        with patch.object(self.owner, '_request_observation', return_value={'criteria': {'x': unknown}}) as call:
            a, am = self.local(self.artifacts[0], 'a')
            b, bm = self.local(artifact, 'b')
        self.assertEqual(call.call_count, 1)  # Same actual 4fps input + boundaries.
        self.assertEqual(a['x']['scoped_measurement_id'], b['x']['scoped_measurement_id'])
        with patch.object(ConditioningVideoVerifier, '_request_observation',
                return_value={'criteria': {'x': atomic()}}) as call:
            for name, video, row, manifest in [('a', self.artifacts[0], a, am), ('b', artifact, b, bm)]:
                audit = review_group(self.owner, self.task, video, {}, self.rules, {'x': [row['x']]},
                    self.owner.root/'judgments'/name, 'scope-0', name, manifest['candidate_hash'])
                self.assertNotIn('cache_reuse', audit['x'])
        self.assertEqual(call.call_count, 2)  # Different 8fps/native evidence.


if __name__ == '__main__':
    unittest.main()
