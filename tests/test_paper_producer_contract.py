import json
import unittest
from evovideo_skill.paper.producer_contract import validate


def raw(value, **extra):
    return json.dumps({'role': 'gate', 'comparisons': {'opaque_pair': {
        'tradeoff_coverage': value, 'reason': 'Observed benefits and limitations.',
        **extra}}}).encode()


class ContractTests(unittest.TestCase):
    def test_all_three_truthful_encodings_are_allowed_without_admission(self):
        for value in ('explicit', 'not_explicit', 'unknown'):
            with self.subTest(value=value):
                result = validate(raw(value))
                self.assertFalse(result['quality_or_success_inferred'])
                self.assertEqual(result['status'], 'PASS_ENCODING_ONLY_NOT_ADMISSION')

    def test_no_narrative_promotion_or_silent_normalization(self):
        for value in ('Benefits outweigh limitations.', ' explicit', 'explicit ',
                      'Explicit', True, None, [], {}):
            with self.subTest(value=value), self.assertRaises(ValueError):
                validate(raw(value))

    def test_explicit_without_any_evidence_is_rejected(self):
        with self.assertRaises(ValueError):
            validate(raw('explicit', reason='  '))

    def test_duplicate_keys_cannot_hide_invalid_encoding(self):
        with self.assertRaises(ValueError):
            validate(b'{"role":"gate","comparisons":{"p":{"tradeoff_coverage":'
                     b'"narrative","tradeoff_coverage":"explicit","reason":"evidence"}}}')

    def test_final_and_empty_returns_are_out_of_scope(self):
        for doc in ({'role': 'final', 'comparisons': {'p': {}}},
                    {'role': 'gate', 'comparisons': {}}):
            with self.subTest(doc=doc), self.assertRaises(ValueError):
                validate(json.dumps(doc).encode())

    def test_bytes_unchanged_and_no_visual_judgments_added(self):
        import hashlib
        before = raw('unknown')
        result = validate(before)
        self.assertEqual(result['input_sha256'], hashlib.sha256(before).hexdigest())
        self.assertFalse(result['input_modified'])
        self.assertNotIn('select_candidate', result)


if __name__ == '__main__':
    unittest.main()
