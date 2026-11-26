from copy import deepcopy
import unittest

from evovideo_skill import conditioning_admission as admission
from evovideo_skill import conditioning_bargaining as bargaining
from evovideo_skill.conditioning_cost import cost_options
from evovideo_skill.quality_axes import build


CFG = {'max_metric_regression': .05,
       'bargaining': {'enabled': True, 'metric_source': 'axes', 'ks_tiebreak': True},
       'cost_objective': {'enabled': True}}


def record(action=0., pre=1., post=1., unknown=(), calls=3):
    values = {'identity_consistency_score': 1., 'background_preservation_score': 1.,
              'motion_coherence': 1., 'visual_quality': 1., 'action_alignment_score': action,
              'story.s0.event.move': action, 'story.s1.event.transfer': action,
              'story.s0.pre.owner': 1., 'story.s0.post.owner': post,
              'story.s1.pre.owner': pre, 'story.s1.post.owner': 1.}
    rules = {k: {'threshold': .9, 'mandatory': True} for k in values}
    measured = {k: v if k not in unknown else None for k,v in values.items()}
    return {'task_id': 'fixture', 'seed': 42, 'evaluation_id': str(calls),
        'status': 'ok' if not unknown else 'evidence_incomplete',
        'score': .9 if not unknown else None, 'criterion_scores': measured,
        'quality_axes': build(measured, rules),
        'verification': {'verifier_protocol': 'fixture-v1', 'profile': {'model': 'fixture'},
            'effective_criterion_contracts': rules,
            'criterion_processing_states': {k: 'measured' if k not in unknown else 'insufficient_evidence' for k in values}},
        'generation_cost': {'calls': calls, 'generated_seconds': calls * 6,
            'normalized_calls': calls / 3, 'normalized_seconds': calls / 3,
            'baseline_calls': 3, 'baseline_generated_seconds': 18, 'objective': cost_options(CFG)},
        'search_cost': {'search_calls': calls, 'search_seconds': calls * 6},
        'bargaining_objective': bargaining.options(CFG),
        'acceptance': {'status': 'failed', 'checks': {}}}


def score(row, key, value):
    row['criterion_scores'][key] = value
    row['quality_axes'] = build(row['criterion_scores'], admission.contracts(row))


class AdmissionTests(unittest.TestCase):
    def test_structural_roles_not_chosen_from_candidate_scores(self):
        roles = admission.roles(admission.contracts(record()))
        self.assertEqual(roles['story.s0.post.owner'], 'intermediate_postcondition')
        self.assertEqual(roles['story.s1.post.owner'], 'last_declared_postcondition')
        self.assertEqual(roles['story.s1.pre.owner'], 'precondition')

    def test_boundary_tradeoff_without_axis_loss_is_not_leaf_veto(self):
        # Two boundary judgments trade places; core actions improve materially.
        a, b = record(post=0.), record(action=1., pre=0., calls=5)
        original = deepcopy((a,b))
        out = admission.compare(a,b,CFG)
        self.assertTrue(out['select_candidate'])
        self.assertIn('story.s1.pre.owner', out['auxiliary_regressions'])
        self.assertEqual(out['strict_compliance']['after']['status'], 'failed')
        self.assertEqual((a,b), original)

    def test_known_identity_loss_still_rejects(self):
        a,b = record(),record(action=1.)
        score(b,'identity_consistency_score',.5)
        out = admission.compare(a,b,CFG)
        self.assertEqual(out['disposition'], 'reject_material_regression')

    def test_core_event_loss_cannot_hide_in_global_action_gain(self):
        a,b = record(),record(action=1.)
        score(a,'story.s0.event.move',1.);score(b,'story.s0.event.move',0.)
        self.assertFalse(admission.compare(a,b,CFG)['select_candidate'])

    def test_final_outcome_is_protected_per_property(self):
        a,b=record(),record(action=1.)
        score(b,'story.s1.post.owner',0.)
        out=admission.compare(a,b,CFG)
        self.assertTrue(any(x['scope']=='last_declared_postcondition' for x in out['material_regressions']))

    def test_unknown_core_defers_not_zero_or_failure(self):
        a,b=record(),record(action=1.,unknown=['story.s1.post.owner'])
        out=admission.compare(a,b,CFG)
        self.assertEqual(out['disposition'],'defer_evidence')
        self.assertEqual(out['material_regressions'],[])
        self.assertIn('story.s1.post.owner',out['unknown_criteria']['after'])

    def test_irrelevant_unknown_does_not_discard_reliable_pair(self):
        a,b=record(),record(action=1.)
        for r in (a,b):
            admission.contracts(r)['diagnostic_unused']={'mandatory':False}
            r['verification']['criterion_processing_states']['diagnostic_unused']='insufficient_evidence'
            r['status']='evidence_incomplete';r['score']=None
        self.assertTrue(admission.compare(a,b,CFG)['select_candidate'])

    def test_uncertain_identity_retains_interval_and_blocks(self):
        a,b=record(),record(action=1.,unknown=['identity_consistency_score'])
        out=admission.compare(a,b,CFG)
        self.assertEqual(out['bargaining_signal']['after_axes']['axis.identity']['bounds'],[0.,1.])
        self.assertEqual(out['disposition'],'defer_evidence')

    def test_audited_conflict_is_not_turned_into_a_pass(self):
        a,b=record(),record(action=1.)
        issue={'story.s1.post.owner':{'audit_id':'review:1','reason':'conflicting evidence'}}
        out=admission.compare(a,b,CFG,after_issues=issue)
        self.assertFalse(out['select_candidate'])
        self.assertEqual(b['criterion_scores']['story.s1.post.owner'],1.)

    def test_cold_paid_cost_not_cached_zero(self):
        a,b=record(),record(action=1.,calls=5)
        out=admission.compare(a,b,CFG)
        self.assertEqual(out['bargaining_signal']['cold_cost']['delta']['calls'],2)
        self.assertAlmostEqual(out['cost_adjusted_mean_gain_bounds'][0],1/6-.04*2/3)
        b['search_cost']={'search_calls':13,'search_seconds':78}
        self.assertEqual(admission.compare(a,b,CFG)['disposition'],'reject_cost_or_axis_floor')

    def test_missing_cost_never_assumed_zero(self):
        a,b=record(),record(action=1.)
        del b['generation_cost']['calls']
        with self.assertRaises(ValueError):admission.compare(a,b,CFG)
        a,b=record(),record(action=1.)
        del b['search_cost']
        with self.assertRaises(ValueError):admission.compare(a,b,CFG)

    def test_protocol_and_source_drift_rejected(self):
        for field in ('profile','verifier_protocol'):
            a,b=record(),record(action=1.);b['verification'][field]='changed'
            with self.assertRaises(ValueError):admission.compare(a,b,CFG)
        a,b=record(),record(action=1.)
        del admission.contracts(b)['story.s1.post.owner']
        with self.assertRaises(ValueError):admission.compare(a,b,CFG)

    def test_no_free_positive_result_at_identical_quality(self):
        self.assertFalse(admission.compare(record(1.),record(1.,calls=5),CFG)['select_candidate'])

    def test_validation_does_not_drop_missing_seed(self):
        out=admission.compare(record(),record(action=1.),CFG)
        self.assertFalse(admission.validate_pairs([out],CFG,[('fixture',42),('fixture',123)])['accepted'])

    def test_no_duplicate_or_mixed_policy_validation(self):
        out=admission.compare(record(),record(action=1.),CFG)
        with self.assertRaises(ValueError):admission.validate_pairs([out,out],CFG,[('fixture',42)])
        out['policy_fingerprint']='other'
        with self.assertRaises(ValueError):admission.validate_pairs([out],CFG,[('fixture',42)])

    def test_repeated_application_is_idempotent(self):
        a,b=record(post=0.),record(action=1.,pre=0.,calls=5)
        self.assertEqual(admission.compare(a,b,CFG),admission.compare(a,b,CFG))

    def test_choice_preserves_budget_and_family_admission(self):
        a,b=record(post=0.),record(action=1.,pre=0.,calls=5)
        args={'additional_call_limit':2,'additional_second_limit':12,'family_admitted':True}
        self.assertTrue(admission.choose(a,b,CFG,**args)['selected_candidate'])
        for change in ({'additional_call_limit':1},{'additional_second_limit':6},{'family_admitted':False}):
            out=admission.choose(a,b,CFG,**(args|change))
            self.assertFalse(out['selected_candidate'])
            self.assertEqual(out['paid_cold_search_cost']['calls'],5)
