"""Full-view endpoint failures must reach the bounded correction unchanged in meaning."""
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from evovideo_skill.conditioning_verifier import (
    ConditioningVideoVerifier, VerifierFormatError, parse_judgment)
from evovideo_skill.criterion_grounding import grounding_output_contract, TemporalGroundingError
from test_physical_motion_isolation import RULE, SPANS, SECRET_STORY, motion, profile


def manifest():
    return {'evaluation_view': {'kind': 'full_video', 'temporal_index': [
        {**span, 'boundary_frames': [
            {'segment_id': span['segment_id'], 'boundary': boundary,
             'source_timestamp_seconds': t, 'media_label': f"{span['segment_id']}:{boundary}"}
            for boundary, t in [('first', span['start_seconds']),
                                ('last', round(span['end_seconds'] - 1 / 24, 6))]]}
        for span in SPANS]}}


def endpoint_response():
    row = motion(1)
    row['evidence'] = SECRET_STORY  # Must not leak from the failed answer into reassessment.
    for span, segment in zip(SPANS, row['segments']):
        segment['evidence_times_seconds'] = [span['start_seconds'], span['start_seconds'] + 3,
                                             span['end_seconds']]
    return {'criteria': {'motion_coherence': row}}


class GroundedReassessmentTests(unittest.TestCase):
    def test_all_endpoint_errors_are_structured_without_changing_the_response(self):
        raw = endpoint_response()
        before = deepcopy(raw)
        with self.assertRaises(TemporalGroundingError) as raised:
            parse_judgment(raw, {'motion_coherence': RULE}, SPANS, manifest())
        issues = raised.exception.issues
        self.assertEqual([r['segment_id'] for r in issues], [0, 1, 2])
        self.assertTrue(all(r['code'] == 'timestamp_out_of_window' for r in issues))
        self.assertTrue(all(r['window']['end_is_exclusive'] for r in issues))
        self.assertEqual(raw, before)

    def test_one_correction_sees_exact_failures_and_real_boundaries_not_prior_verdict(self):
        for corrected_score in (1, .25, None):
            with self.subTest(score=corrected_score), TemporaryDirectory() as tmp:
                owner = ConditioningVideoVerifier(profile(), tmp)
                path = Path(tmp) / 'group.json'
                initial = endpoint_response()
                corrected = {'criteria': {'motion_coherence': motion(corrected_score)}}
                if corrected_score is not None:
                    for span, row in zip(SPANS, corrected['criteria']['motion_coherence']['segments']):
                        row['evidence_times_seconds'] = [span['start_seconds'], round(span['end_seconds'] - 1/24, 6)]
                with patch.object(owner, 'request', side_effect=[initial, corrected]) as call:
                    result = owner._observe_group(path, {'criteria': {'motion_coherence': RULE},
                        'original_task': {'prompt': SECRET_STORY}, 'evidence_manifest': manifest()},
                        [], 'unit', {'motion_coherence': RULE}, SPANS)
                    cached = owner._observe_group(path, {'evidence_manifest': manifest()},
                        [], 'unit', {'motion_coherence': RULE}, SPANS)
                self.assertEqual(call.call_count, 2)
                self.assertEqual(result, cached)
                self.assertEqual(result['motion_coherence']['score'], corrected_score)
                sent = json.loads(call.call_args_list[1].args[0])
                issues = sent['format_feedback']['validation_errors'][0]['issues']
                self.assertEqual([r['segment_id'] for r in issues], [0, 1, 2])
                self.assertNotIn('previous_response', sent['format_feedback'])
                self.assertNotIn(SECRET_STORY, json.dumps(sent))
                for attempt in range(2):
                    payload = json.loads(call.call_args_list[attempt].args[0])
                    contract = payload['output_contract']['grounding_fields']['motion_coherence']['evidence_times_seconds']
                    last = [r['source_timestamp_seconds'] for r in contract['supplied_boundary_frames'] if r['boundary'] == 'last']
                    self.assertEqual(last, [5.958333, 11.958333, 17.958333])
                self.assertEqual(json.loads(path.with_suffix('.raw.json').read_text()), initial)
                self.assertEqual(json.loads(path.with_suffix('.correction-1.raw.json').read_text()), corrected)

    def test_repeated_invalid_endpoints_remain_invalid_after_exactly_two_calls(self):
        with TemporaryDirectory() as tmp:
            owner = ConditioningVideoVerifier(profile(), tmp)
            path = Path(tmp) / 'group.json'
            raw = endpoint_response()
            with patch.object(owner, 'request', return_value=raw) as call:
                with self.assertRaisesRegex(VerifierFormatError, 'timestamp_out_of_window'):
                    owner._observe_group(path, {'criteria': {'motion_coherence': RULE},
                        'evidence_manifest': manifest()}, [], 'unit', {'motion_coherence': RULE}, SPANS)
            self.assertEqual(call.call_count, 2)
            self.assertFalse(path.exists())
            self.assertEqual(json.loads(path.with_suffix('.correction-1.raw.json').read_text()), raw)

    def test_boundary_hints_are_not_generated_or_taken_from_another_window(self):
        source = manifest()
        frame = source['evaluation_view']['temporal_index'][0]['boundary_frames'][1]
        for changes in ({'source_timestamp_seconds': 6}, {'source_timestamp_seconds': float('nan')},
                        {'segment_id': 1}, {'media_label': ''}):
            broken = deepcopy(source)
            broken['evaluation_view']['temporal_index'][0]['boundary_frames'][1].update(changes)
            field = grounding_output_contract({'motion_coherence': RULE}, SPANS, broken)['motion_coherence']['evidence_times_seconds']
            self.assertFalse(any(r['segment_id'] == 0 and r['boundary'] == 'last'
                                 for r in field['supplied_boundary_frames']))
        empty = grounding_output_contract({'motion_coherence': RULE}, SPANS, {})
        self.assertNotIn('supplied_boundary_frames', empty['motion_coherence']['evidence_times_seconds'])


if __name__ == '__main__':
    unittest.main()
