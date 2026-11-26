"""Compatible metadata is not a new visual observation or a relaxed verdict."""
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from evovideo_skill.conditioning_verifier import ConditioningVideoVerifier, parse_judgment
from evovideo_skill.scoped_judgment import normalize_envelope, project
from test_conditioning_verifier import profile
from test_scoped_judgment import SPANS, STATE, decision


class ScopedEnvelopeCompatibilityTests(unittest.TestCase):
    def setUp(self):
        self.rules = {'state': deepcopy(STATE)}
        self.manifest = {'windows': SPANS, 'evaluation_view': {'segment_id': 2}}

    def test_positive_negative_unknown_preserve_content_and_source(self):
        for outcome, score in [('satisfied', 1), ('violated', 0), ('unknown', None)]:
            raw = {'criteria': {'state': decision(outcome)}, 'segment_id': 2}
            before = deepcopy(raw)
            canonical = normalize_envelope(raw, self.rules, self.manifest)
            self.assertEqual(canonical, {'criteria': before['criteria']})
            parsed = parse_judgment(project(raw, self.rules, self.manifest),
                                    self.rules, SPANS, self.manifest)
            self.assertEqual(parsed['state']['score'], score)
            self.assertEqual(raw, before)

    def test_bad_scope_types_other_fields_and_missing_host_evidence_rejected(self):
        for value in (True, 2.0, '2', None, 1, 3):
            with self.subTest(value=value), self.assertRaises(ValueError):
                normalize_envelope({'criteria': {}, 'segment_id': value}, self.rules, self.manifest)
        for raw, rules, manifest in [
            ({'criteria': {}, 'segment_id': 2, 'score': 1}, self.rules, self.manifest),
            ({'criteria': {}, 'segment_id': 2}, {'global': {}}, self.manifest),
            ({'criteria': {}, 'segment_id': 2}, self.rules, {}),
            ({'criteria': {}, 'segment_id': 2}, self.rules, {'evaluation_view': {'segment_id': 1}}),
        ]:
            with self.subTest(raw=raw, manifest=manifest), self.assertRaises(ValueError):
                normalize_envelope(raw, rules, manifest)

    def test_content_errors_still_rejected_after_metadata_normalization(self):
        for row in [decision(score=1), decision(evidence_times_seconds=[7]),
                    decision(segment_id=2), decision(assessment=None)]:
            with self.subTest(row=row), self.assertRaises(ValueError):
                parse_judgment(project({'criteria': {'state': row}, 'segment_id': 2},
                    self.rules, self.manifest), self.rules, SPANS, self.manifest)

    def test_live_group_uses_one_call_and_records_normalization_without_editing_raw(self):
        with TemporaryDirectory() as tmp:
            verifier = ConditioningVideoVerifier(profile(repeats=1), tmp)
            path = Path(tmp)/'group.json'
            raw = {'criteria': {'state': decision()}, 'segment_id': 2}
            with patch.object(verifier, '_request_observation', return_value=raw) as call:
                rows = verifier._observe_group(path, {'original_task': {},
                    'criteria': self.rules, 'evidence_manifest': self.manifest}, [],
                    'fixture', self.rules, SPANS)
            self.assertEqual(call.call_count, 1)
            self.assertEqual(rows['state']['score'], 0)
            self.assertEqual(json.loads(path.with_suffix('.raw.json').read_text()), raw)
            self.assertFalse(json.loads(path.with_suffix('.envelope-0.json').read_text())['judgment_content_changed'])
            self.assertFalse(path.with_suffix('.request-1.json').exists())


if __name__ == '__main__':
    unittest.main()
