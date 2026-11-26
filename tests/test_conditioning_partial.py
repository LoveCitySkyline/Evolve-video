from copy import deepcopy
import unittest
import json
from unittest.mock import patch

from evovideo_skill import conditioning_partial as partial
from evovideo_skill.conditioning_cost import cost_options


def record(seed, score=.5, identity=.8, action=.4, calls=3):
    return {'status': 'ok', 'task_id': 'task', 'seed': seed, 'score': score,
        'evaluation_id': f'{seed}-{score}-{calls}', 'graph_id': 'g', 'episode': 'train/task',
        'criterion_scores': {'identity': identity, 'action': action},
        'verification': {'verifier_protocol': 'fixture'},
        'generation_cost': {'calls': calls, 'generated_seconds': calls * 6,
            'normalized_calls': calls / 3, 'normalized_seconds': calls / 3,
            'baseline_calls': 3, 'baseline_generated_seconds': 18,
            'objective': cost_options({'cost_objective': {'enabled': True}})}}


class PartialEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.seeds = [42, 123, 456]
        self.before = [record(s) for s in self.seeds]
        self.after = [record(s, .7, .9, .6, 4) for s in self.seeds]

    def contrast(self):
        return partial.contrast({'before': self.before, 'after': self.after},
                                {'before': -1, 'after': 1}, self.seeds)

    def test_one_unknown_retains_other_dimensions_and_full_denominator(self):
        self.after[-1].update(status='evidence_incomplete', score=None)
        self.after[-1]['criterion_scores']['action'] = None
        result = self.contrast()
        self.assertIsNone(result['quality']['mean'])
        self.assertAlmostEqual(result['quality']['lower'], (.2 + .2 - .5) / 3)
        self.assertAlmostEqual(result['quality']['upper'], (.2 + .2 + .5) / 3)
        self.assertAlmostEqual(result['complete_metric_deltas']['identity'], .1)
        self.assertNotIn('action', result['complete_metric_deltas'])
        self.assertEqual(result['metrics']['action']['unresolved_seeds'], [456])
        self.assertEqual(result['cost']['means']['calls'], 1)
        self.assertIsNone(result['cost']['pairs'][-1]['net_gain'])
        self.assertFalse(result['selection_eligible'])

    def test_missing_seed_is_not_removed_or_zero_cost(self):
        self.after.pop()
        result = self.contrast()
        self.assertEqual(result['quality']['planned_count'], 3)
        self.assertEqual(result['quality']['measured_count'], 2)
        self.assertFalse(result['cost']['complete'])
        self.assertIsNone(result['cost']['means'])

    def test_no_observations_is_interval_not_mean_zero(self):
        self.before = self.after = []
        q = self.contrast()['quality']
        self.assertIsNone(q['mean'])
        self.assertEqual((q['lower'], q['upper']), (-1, 1))

    def test_negative_gain_and_cost_savings_retained(self):
        self.after = [record(s, .3, .6, .2, 2) for s in self.seeds]
        r = self.contrast()
        self.assertAlmostEqual(r['quality']['mean'], -.2)
        self.assertEqual(r['cost']['means']['calls'], -1)

    def test_unknown_status_masks_numeric_leftovers(self):
        details = record(42)
        details['evaluation'] = {'criterion_scores': {'identity': .9, 'action': 0., 'dispute': 1.},
            'verification_metadata': {'verifier_protocol': 'fixture', 'unobserved_criteria': ['action'],
                'disagreement_criteria': ['dispute'], 'criterion_processing_states': {'identity': 'measured'}}}
        before = deepcopy(details)
        result = partial.partial_record(details)
        self.assertEqual(result['criterion_scores'], {'identity': .9})
        self.assertIsNone(result['score'])
        self.assertNotIn('reward', result)
        self.assertEqual(details, before)

    def test_all_complete_agrees_with_paired_effect(self):
        from evovideo_skill.conditioning_memory import paired_effect
        old = paired_effect(self.before, self.after)
        new = self.contrast()
        self.assertAlmostEqual(old['gain'], new['quality']['mean'])
        self.assertEqual(old['metric_deltas'], new['complete_metric_deltas'])
        self.assertAlmostEqual(old['cost_effect']['net_gain'], new['cost']['means']['net_gain_lower'])
        self.assertEqual(new['quality']['lower'], new['quality']['upper'])

    def test_mixed_contract_or_duplicates_rejected(self):
        self.after[0]['verification']['verifier_protocol'] = 'different'
        with self.assertRaisesRegex(ValueError, 'contract changed'):
            self.contrast()
        self.after = [record(42), record(42)]
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            self.contrast()

    def test_factorial_dimensions_survive_unknown_sibling(self):
        cells = {k: [record(s, score, score, score) for s in self.seeds]
                 for k, score in [('anchor', .2), ('a', .3), ('b', .4), ('joint', .8)]}
        cells['b'][-1].update(status='evidence_incomplete', score=None)
        cells['b'][-1]['criterion_scores']['action'] = None
        report = partial.experiment('task', self.seeds, cells['anchor'], cells)
        effect = report['interaction']
        self.assertAlmostEqual(effect['complete_metric_deltas']['identity'], .3)
        self.assertIsNone(effect['quality']['mean'])
        self.assertNotIn('action', effect['complete_metric_deltas'])
        self.assertEqual(report['complete_cells'], ['anchor', 'a', 'joint'])
        self.assertFalse(partial.complete(cells['b'], self.seeds))


class PartialRunnerTests(unittest.TestCase):
    def setUp(self):
        import test_conditioning_interactions as harness
        harness.InteractionRunnerTests.setUp(self)
        self.config['unresolved_policy'] = 'continue'

    def test_partial_parent_continues_all_seeds_and_cache_does_not_retry(self):
        original = self.ev.rollout

        def execute(task, graph, **kwargs):
            result = original(task, graph, **kwargs)
            cfg = graph.nodes[-1].config
            result.artifact.metadata['vlm_evaluation'] = {
                'criterion_scores': {'identity': .8},
                'verification_metadata': {'verifier_protocol': 'fixture'}}
            if 'reference_ids' not in cfg and 'duration_seconds' not in cfg and task.metadata['evaluation_seed'] == 42:
                result.artifact.metadata['vlm_evaluation'].update(evaluation_status='needs_review')
                result.artifact.metadata['vlm_evaluation']['verification_metadata'].update(
                    unobserved_criteria=['action'], disagreement_criteria=[], scope_issues={})
            return result

        with patch.object(self.ev, 'rollout', side_effect=execute), \
                patch.object(self.runner.planner, 'propose', wraps=self.runner.planner.propose) as propose:
            self.runner.learn()
        self.assertTrue(propose.called)
        request = propose.call_args_list[0].args[0]
        self.assertEqual(len(request['state']['observations']), 3)
        self.assertEqual(request['state']['observations'][0]['measurement_status'], 'partial')
        self.assertTrue(request['partial_training_evidence'])
        self.assertEqual(request['partial_training_evidence'][0]['comparisons_to_parent']['anchor']['quality']['mean'], None)
        report = json.loads((self.runner.root / 'interactions/0000.json').read_text())
        self.assertEqual(set(report['cells']), {'anchor', 'a', 'b', 'joint'})
        self.assertTrue(all(len(rows) == 3 for rows in report['cells'].values()))
        self.assertEqual(report['selected_cell'], 'parent')
        self.assertEqual(report['comparisons_to_parent'], {})
        self.assertTrue(report['partial_learning']['comparisons_to_parent']['a']['cost']['complete'])
        task = self.dataset.train[0]
        budget = self.runner.ledger.reserved_calls
        with patch.object(self.ev, 'rollout', side_effect=AssertionError('must not regenerate or reverify')):
            cached = self.runner.training_records(task, self.runner.baseline, 'train/' + task.task_id, True)
        self.assertIsNone(cached[0]['score'])
        self.assertEqual(self.runner.ledger.reserved_calls, budget)

    def test_training_partial_cannot_enter_test_planner_or_change_acceptance(self):
        from evovideo_skill.conditioning_workspace import planner_project
        task = self.dataset.train[0]
        r = partial.partial_record(record(42))
        r.update(task_id=task.task_id, episode='test/adaptive/' + task.task_id)
        with self.assertRaises(ValueError):
            planner_project(task, self.runner.baseline, [r], r['episode'] + '/1')

    def test_active_bargaining_can_explore_with_partial_parent(self):
        from evovideo_skill.conditioning_search import search_options
        self.config['active_graph_search'] = {'enabled': True}
        self.config['bargaining'] = {'enabled': True, 'metric_source': 'criteria', 'metrics': ['identity']}
        self.runner.search_options = search_options(self.config)
        self.test_partial_parent_continues_all_seeds_and_cache_does_not_retry()

    def test_partial_context_is_compact_and_scoped(self):
        task = self.dataset.train[0]
        from evovideo_skill.conditioning_memory import task_state
        scope = {k: task_state(task)[k] for k in ('family', 'mode', 'requires_audio')}
        self.runner.state['partial_learning'] = {
            '0': {'scope': scope, 'partial_cells': ['a'], 'cost': {'pairs': [1, 2], 'means': {'calls': 1}}},
            '1': {'scope': {**scope, 'family': 'different'}, 'partial_cells': ['a']}}
        result = self.runner.partial_training_context(task)
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]['cost'], {'means': {'calls': 1}})
        self.assertEqual(self.runner.state['partial_learning']['0']['cost']['pairs'], [1, 2])


class PartialSearchTests(unittest.TestCase):
    def setUp(self):
        import test_conditioning_graph_search as harness
        harness.SearchTests.setUp(self)

    def test_incomplete_parent_keeps_cost_cap_without_fake_bargaining_gain(self):
        import test_conditioning_graph_search as harness
        from evovideo_skill.conditioning_search import SignedInteractionGraph
        self.config['bargaining'] = {'enabled': True}
        self.before[0].update(status='evidence_incomplete', score=None)
        chosen, audit, _ = harness.SearchTests.select(self, SignedInteractionGraph())
        self.assertIsNotNone(chosen)
        # Ranking must work even though complete bargaining.profile cannot.
        self.assertTrue(audit['ranked_pairs'])
        self.config['bargaining'].update(max_call_ratio=.5, ideal_call_ratio=.25,
                                         max_second_ratio=.5, ideal_second_ratio=.25)
        _, limited, _ = harness.SearchTests.select(self, SignedInteractionGraph())
        self.assertTrue(any('deployment cost limits' in row['error'] for row in limited['rejected_pairs']))
        # Keep the global complete-factorial budget check independent as well.
        chosen, _, _ = harness.SearchTests.select(self, SignedInteractionGraph(), remaining={'calls': 0, 'seconds': 0})
        self.assertIsNone(chosen)

    def pool(self):
        import test_conditioning_graph_search as harness
        return harness.SearchTests.pool(self)


if __name__ == '__main__':
    unittest.main()
