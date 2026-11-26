from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from evovideo_skill.conditioning_verifier import combine_window_judgments
from evovideo_skill.models import VideoTask
from test_owned_observations import load_script


class SavedEnvelopeReplayTests(unittest.TestCase):
    def setUp(self):
        self.script = load_script('replay_scoped_envelopes')
        self.tmp = TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.folder = Path(self.tmp.name)
        self.spans = [{'segment_id': 0, 'start_seconds': 0, 'end_seconds': 6}]
        self.rule = {'mandatory': True, 'threshold': .85, 'aggregation': 'minimum_over_segments',
                     'fixed_window_coverage': True}
        self.local = {**self.rule, 'story_shot_index': 0, 'window_component_of_global': True}
        self.manifest = {'windows': self.spans, 'evaluation_view': {'segment_id': 0}}
        self.task = VideoTask('fixture', 'scene stays fixed', duration_seconds=6,
                              metadata={'evaluation': {'scene_geometry': self.rule}})

    def observation(self):
        full = {'status': 'observed', 'score': .9, 'confidence': .9, 'evidence': 'Full view.',
                'segments': [{'segment_id': 0, 'status': 'observed', 'score': .9, 'evidence': 'Full view.'}]}
        invalid = deepcopy(full)
        invalid.update(status='unobserved', score=None, processing_status='invalid_response')
        invalid['segments'][0].update(status='unobserved', score=None)
        combined = combine_window_judgments(full, [invalid], self.spans)
        return {'source': {'case_id': 'fixture'}, 'acceptance': {'status': 'unknown'},
            'evaluation': {'evaluation_status': 'needs_review', 'criterion_scores': {},
                'criterion_evidence': {'scene_geometry': 'Format failure.'},
                'criterion_observations': {'scene_geometry': [combined]},
                'verification_metadata': {**self.manifest, 'judgment_path': str(self.folder),
                    'unobserved_criteria': ['scene_geometry'], 'disagreement_criteria': [],
                    'criterion_processing_states': {'scene_geometry': 'invalid_response'},
                    'effective_criterion_contracts': {'scene_geometry': self.rule},
                    'criterion_contracts': {'scene_geometry': self.rule},
                    'response_format_failures': [{'group': 0, 'repeat': 0}]}}}

    def response(self, score, attempt=0, scope=0):
        request = {'criteria': {'scene_geometry': self.local}, 'evidence_manifest': self.manifest}
        raw = {'segment_id': scope, 'criteria': {'scene_geometry': {
            'status': 'unobserved' if score is None else 'observed', 'score': score,
            'confidence': .9, 'evidence': 'Saved visible evidence or genuine ambiguity.'}}}
        stem = self.folder/'group-000-repeat-0'
        Path(str(stem)+f'.request-{attempt}.json').write_text(json.dumps(request))
        Path(str(stem)+('.raw.json' if attempt == 0 else '.correction-1.raw.json')).write_text(json.dumps(raw))

    def test_first_valid_negative_not_higher_correction_and_sources_unchanged(self):
        self.response(0); self.response(1, attempt=1)
        obs = self.observation(); original = deepcopy(obs)
        before = {p.name: p.read_bytes() for p in self.folder.iterdir()}
        result = self.script.replay_case(obs, self.task)
        self.assertEqual(result['reconstructed_status'], 'complete')
        self.assertEqual(result['reconstructed_acceptance'], 'failed')
        self.assertEqual(result['changes'][0]['recovered_score'], 0)
        self.assertEqual(len(result['attempts']), 1)
        self.assertEqual(original, obs)
        self.assertEqual(before, {p.name: p.read_bytes() for p in self.folder.iterdir()})

    def test_unknown_is_not_rescored_or_retried(self):
        self.response(None); self.response(1, attempt=1)
        result = self.script.replay_case(self.observation(), self.task)
        self.assertEqual(result['reconstructed_status'], 'needs_review')
        self.assertEqual(result['processing_summary'], {'insufficient_evidence': 1})
        self.assertIsNone(result['changes'][0]['recovered_score'])
        self.assertEqual(len(result['attempts']), 1)

    def test_full_video_low_is_preserved_and_wrong_scope_not_repaired(self):
        self.response(1)
        result = self.script.replay_case(self.observation(), self.task)
        self.assertEqual(result['acceptance_checks']['scene_geometry']['score'], .9)
        self.response(1, scope=1)
        result = self.script.replay_case(self.observation(), self.task)
        self.assertEqual(result['changes'], [])
        self.assertEqual(result['reconstructed_status'], 'needs_review')


if __name__ == '__main__':
    unittest.main()
