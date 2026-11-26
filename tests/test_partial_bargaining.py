from copy import deepcopy
from itertools import product
import random
import unittest

from evovideo_skill import conditioning_bargaining as old
from evovideo_skill import conditioning_partial_bargaining as bounded
from evovideo_skill.conditioning_cost import cost_options


CONFIG = {'bargaining': {'enabled': True, 'metric_source': 'axes', 'ks_tiebreak': True}}


def record(values, unknown=(), calls=4):
    values = dict(values)
    axes = {}
    for k, v in values.items():
        axes['axis.' + k] = {'score': None if k in unknown else v,
            'status': 'unknown' if k in unknown else 'measured',
            'members': [k], 'components': {k: [k]}, 'missing': [k] if k in unknown else [],
            'aggregation': 'minimum_of_component_means'}
    return {'task_id': 't', 'seed': 42, 'status': 'evidence_incomplete' if unknown else 'ok',
        'score': None if unknown else .5, 'criterion_scores': values,
        'quality_axes': {'protocol': 'story-quality-axes-v1', 'axes': axes},
        'verification': {'verifier_protocol': 'frozen', 'profile': {'model': 'fixture'},
                         'criterion_processing_states': {k: 'insufficient_evidence' if k in unknown else 'measured' for k in values}},
        'generation_cost': {'calls': calls, 'generated_seconds': calls * 6,
            'normalized_calls': calls / 4, 'normalized_seconds': calls / 4,
            'baseline_calls': 4, 'baseline_generated_seconds': 24,
            'objective': cost_options({})}, 'bargaining_objective': old.options(CONFIG)}


def original(a, b, cfg=CONFIG):
    o = old.options(cfg)
    return old.annotate({}, [a], [b])['bargaining']['selection_signal']


class BoundsTests(unittest.TestCase):
    def test_complete_signal_matches_original_primary_and_tie(self):
        for va, vb in [({'i': .4, 'a': .8}, {'i': .6, 'a': .9}),
                       ({'i': 0, 'a': .3}, {'i': 0, 'a': .8}),
                       ({'i': .8, 'a': .9}, {'i': .6, 'a': .9})]:
            a, b = record(va), record(vb, calls=5)
            result = bounded.pair_signal(a, b, CONFIG)
            for endpoint in result['selection_signal_bounds']:
                self.assertAlmostEqual(endpoint, original(a, b), places=12)

    def test_unknown_not_zero_and_stale_numeric_value_masked(self):
        a = record({'i': .6, 'a': .7})
        b = record({'i': .9, 'a': 0}, unknown=['a'])
        r = bounded.pair_signal(a, b, CONFIG)
        self.assertEqual(r['after_axes']['axis.a']['bounds'], [0, 1])
        self.assertAlmostEqual(r['axis_gain_bounds']['axis.i'][0], .3)
        self.assertNotIn('a', r['measured_metric_deltas'])
        self.assertIsNone(b['score'])
        self.assertFalse(r['selection_eligible'])

    def test_partial_state_mean_retains_declared_shot_phase_weights(self):
        r = record({'x': .2, 'y': 0, 'z': .8}, ['y'])
        r['quality_axes']['axes'] = {'axis.state': {'score': None, 'status': 'unknown',
            'members': ['x', 'y', 'z'], 'components': {'0:pre': ['x', 'y'], '0:post': ['z'], '1:post': ['z']},
            'aggregation': 'equal_shot_then_phase_then_criterion_mean', 'missing': ['y']}}
        out = bounded.axis_bounds(r)['axis.state']
        self.assertAlmostEqual(out['bounds'][0], ((.1 + .8) / 2 + .8) / 2)
        self.assertAlmostEqual(out['bounds'][1], ((.6 + .8) / 2 + .8) / 2)
        self.assertEqual(out['unknown_members'], ['y'])

    def test_zero_conjunction_determines_parent_but_not_child(self):
        r = record({'x': 0, 'y': .9}, ['y'])
        r['quality_axes']['axes'] = {'axis.action': {'score': None, 'status': 'unknown',
            'members': ['x', 'y'], 'components': {'event': ['x', 'y']},
            'aggregation': 'mean_of_event_conjunctions', 'missing': ['y']}}
        a = bounded.axis_bounds(r)['axis.action']
        self.assertEqual(a['bounds'], [0, 0])
        self.assertEqual(a['unknown_members'], ['y'])
        self.assertEqual(r['status'], 'evidence_incomplete')

    def test_saved_search_cost_counts_anchor_and_rejected_attempt(self):
        a = record({'i': .8, 'a': .9})
        b = record({'i': .9, 'a': .9})
        r = bounded.pair_signal(a, b, CONFIG, {'search_calls': 7, 'search_seconds': 42})
        self.assertEqual(r['cold_cost']['delta']['calls'], 3)
        self.assertEqual(r['cold_cost']['delta']['generated_seconds'], 18)
        self.assertEqual(r['cold_cost']['after']['normalized_calls'], 1.75)

    def test_more_cost_can_reduce_signal_with_unknown_axis(self):
        a = record({'i': .9, 'a': .9}, ['a'])
        b = record({'i': .9, 'a': .9}, ['a'])
        x = bounded.pair_signal(a, b, CONFIG, {'search_calls': 5, 'search_seconds': 30})
        y = bounded.pair_signal(a, b, CONFIG, {'search_calls': 15, 'search_seconds': 90})
        self.assertLess(y['after_profile']['cost_attainment'], x['after_profile']['cost_attainment'])
        self.assertLess(y['after_profile']['score'][1], x['after_profile']['score'][1])

    def test_missing_cost_raises_never_free(self):
        a, b = record({'i': .5}), record({'i': .6})
        del b['generation_cost']['generated_seconds']
        with self.assertRaisesRegex(ValueError, 'missing is not zero'):
            bounded.pair_signal(a, b, CONFIG)

    def test_contract_and_pair_drift_rejected(self):
        a, b = record({'i': .5}), record({'i': .6})
        for field, value in [('task_id', 'different'), ('seed', 123)]:
            c = deepcopy(b); c[field] = value
            with self.assertRaises(ValueError): bounded.pair_signal(a, c, CONFIG)
        c = deepcopy(b); c['verification']['profile']['model'] = 'different'
        with self.assertRaises(ValueError): bounded.pair_signal(a, c, CONFIG)
        c = deepcopy(b); c['quality_axes']['axes']['axis.i']['components'] = {'other': ['i']}
        with self.assertRaises(ValueError): bounded.pair_signal(a, c, CONFIG)

    def test_cached_axis_cannot_override_unknown_leaf(self):
        r = record({'i': .5}, ['i'])
        r['quality_axes']['axes']['axis.i'].update(score=.99, status='measured', missing=[])
        self.assertEqual(bounded.axis_bounds(r)['axis.i']['bounds'], [0, 1])

    def test_observed_negative_delta_preserved(self):
        a, b = record({'i': .8, 'a': .7}, ['a']), record({'i': .2, 'a': .4}, ['a'])
        r = bounded.pair_signal(a, b, CONFIG)
        self.assertAlmostEqual(r['measured_metric_deltas']['i'], -.6)

    def test_containment_over_completed_unknown_values_including_ties(self):
        rng = random.Random(1729)
        for _ in range(30):
            av, bv = {'i': rng.choice([0, .2, .5, .8]), 'a': .4}, {'i': rng.choice([0, .3, .5, .9]), 'a': .6}
            a, b = record(av, ['a']), record(bv, ['a'], calls=rng.choice([4, 5, 7]))
            lo, hi = bounded.pair_signal(a, b, CONFIG)['selection_signal_bounds']
            for x, y in product([0, .2, .5, .8, 1], repeat=2):
                complete_a = record({**av, 'a': x})
                complete_b = record({**bv, 'a': y}, calls=b['generation_cost']['calls'])
                value = original(complete_a, complete_b)
                self.assertGreaterEqual(value + 1e-10, lo)
                self.assertLessEqual(value - 1e-10, hi)

    def test_pure_no_mutation(self):
        a, b = record({'i': .8, 'a': .7}, ['a']), record({'i': .9, 'a': .4}, ['a'])
        saved = deepcopy((a, b, CONFIG))
        bounded.pair_signal(a, b, CONFIG, {'search_calls': 5, 'search_seconds': 30})
        self.assertEqual((a, b, CONFIG), saved)


if __name__ == '__main__':
    unittest.main()
