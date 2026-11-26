import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from test_conditioning_partial import record

SPEC = importlib.util.spec_from_file_location('recover_partial_conditioning',
    Path(__file__).resolve().parents[1] / 'scripts/recover_partial_conditioning.py')
RECOVERY = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(RECOVERY)


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.write('protocol.json', {'config': {'evaluation_seeds': [42, 123, 456]}})
        self.write('checkpoint.json', {'ledger': {'reserved_calls': 12, 'reserved_seconds': 72}})
        for seed in (42, 123, 456):
            row = record(seed)
            row.update(graph_id='base', evaluation_id=f'base-{seed}')
            self.write(f'evaluations/base-{seed}.json', row)
        row = record(42, .7)
        row.update(graph_id='candidate', evaluation_id='candidate-42')
        self.write('evaluations/candidate-42.json', row)
        row = record(123)
        row.update(graph_id='candidate', evaluation_id='candidate-123', status='evidence_incomplete',
            evaluation={'criterion_scores': {'identity': .9}, 'verification_metadata': {
                'verifier_protocol': 'fixture', 'unobserved_criteria': ['action']}})
        self.write('unobserved_evaluations/candidate-123.json', row)
        self.write('interactions/0000.json', {'iteration': 0, 'task_id': 'task', 'parent_graph': 'base',
            'status': 'evidence_incomplete', 'failed_cell': 'a',
            'cells': {'anchor': [{'evaluation_id': f'base-{s}'} for s in (42, 123, 456)],
                      'a': [{'evaluation_id': 'candidate-42'}]},
            'unknown_evaluation': {'evaluation_id': 'candidate-123'}})

    def write(self, name, value):
        p = self.root / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(value))

    def test_old_early_exit_keeps_unknown_and_missing_seed_without_any_mutation(self):
        before = {str(p): p.read_bytes() for p in self.root.rglob('*.json')}
        result = RECOVERY.recover(self.root)
        self.assertEqual(result['model_calls'], 0)
        self.assertEqual(result['generation_calls'], 0)
        self.assertEqual(result['original_budget']['reserved_calls'], 12)
        exp = result['experiments'][0]
        self.assertEqual(exp['complete_cells'], ['anchor'])
        a = exp['comparisons_to_anchor']['a']
        self.assertEqual(a['quality']['measured_count'], 1)
        self.assertEqual(a['quality']['unresolved_seeds'], [123, 456])
        self.assertIsNone(a['quality']['mean'])
        self.assertEqual(a['metrics']['identity']['measured_count'], 2)
        self.assertFalse(a['cost']['complete'])
        self.assertEqual(exp['recovered_complete_pair_effects'], {})
        self.assertEqual({str(p): p.read_bytes() for p in self.root.rglob('*.json')}, before)

    def test_test_observations_cannot_fill_training_missing_seed(self):
        row = record(456, 1.)
        row.update(graph_id='candidate', evaluation_id='test-456', episode='test/direct/task')
        self.write('evaluations/test-456.json', row)
        exp = RECOVERY.recover(self.root)['experiments'][0]
        self.assertNotIn('test-456', exp['saved_evaluation_ids'])
        self.assertEqual(exp['comparisons_to_anchor']['a']['quality']['measured_count'], 1)

    def test_duplicate_graph_seed_is_not_cherry_picked(self):
        row = record(42, 1.)
        row.update(graph_id='candidate', evaluation_id='another-42')
        self.write('evaluations/another-42.json', row)
        exp = RECOVERY.recover(self.root)['experiments'][0]
        self.assertEqual(exp['status'], 'invalid_saved_evidence')
        self.assertIn('duplicate', exp['error'])


if __name__ == '__main__':
    unittest.main()
