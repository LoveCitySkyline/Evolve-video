"""Automatic review contracts, durable budgets, paired abstentions and real media."""
from copy import deepcopy
from contextlib import redirect_stdout
import io
import errno
import sys
import json
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from evovideo_skill.verifier_review import (options, ReviewLedger, ReviewBudgetExhausted,
    validate_checks, uncertain, review_group, add_boundary_crops, fit_review_samples, REVIEW_SYSTEM)
from evovideo_skill.conditioning_verifier import ConditioningVideoVerifier, resolve_profiles
from evovideo_skill.runtime import RuntimeSettings
from evovideo_skill.models import VideoArtifact, VideoTask


def atomic(outcome='violated', prerequisite='supported'):
    verdict = {'satisfied': 'supported', 'violated': 'contradicted', 'unknown': 'unknown'}[outcome]
    checks = {key: {'status': prerequisite, 'evidence': 'Visible in cited original frames.'}
              for key in ('referents', 'visibility', 'temporal_scope')}
    checks['predicate'] = {'status': verdict, 'evidence': 'Source predicate checked.',
        'components': [{'source_quote': 'object on tray', 'status': verdict, 'evidence': 'Observed state.'}]}
    return {'confidence': .8, 'evidence': 'Observed state at end.', 'assessment': {'outcome': outcome},
            'evidence_refs': [] if outcome == 'unknown' else ['s0:last'], 'atomic_checks': checks}


class ReviewUnitTests(unittest.TestCase):
    def test_confirmation_count_and_story350_single_pass_profiles(self):
        self.assertEqual(options()['confirmations'], 2)
        for bad in (0, 3, True, 1.5, '1'):
            with self.assertRaisesRegex(ValueError, 'confirmations'):
                options({'confirmations': bad})
        root = Path(__file__).resolve().parents[1]
        for path in (root / 'configs').glob('h3_story350_*.json'):
            profiles = resolve_profiles(json.loads(path.read_text()), RuntimeSettings(), require_keys=False)
            for phase in ('runtime', 'final'):
                profile = profiles[phase]
                self.assertEqual(profile['repeats'], 1)
                self.assertEqual(profile['auto_review']['confirmations'], 1)
                self.assertEqual(profile['auto_review']['max_calls_per_criterion'], 2)
                self.assertEqual(profile['auto_review']['max_calls_per_video'], 8)
                self.assertEqual(profile['max_request_bytes'], 48000000)

    def test_host_primary_proposition_quote_is_valid_but_wrong_fact_is_not(self):
        from evovideo_skill.verifier_review import add_review_contract
        records = json.loads((Path(__file__).parent / 'fixtures/verifier_v221_nested_facts.json').read_text())
        name = next(iter(records['review']['criteria']))
        rule = records['request_excerpt']['criterion']
        criteria = {name: rule}
        raw = records['review']
        clean = validate_checks(raw, criteria)
        # Source quote is legitimate. This does NOT make the whole response valid:
        # its fact observation still uses status instead of value and lacks basis.
        from evovideo_skill.verifier_facts import validate_facts
        with self.assertRaisesRegex(ValueError, 'missing observation fields'):
            validate_facts(name, rule, clean['criteria'][name], {})
        payload = {'criteria': criteria, 'output_contract': {'fields': {name: {}}}}
        add_review_contract(payload)
        self.assertEqual(payload['output_contract']['predicate_sources'][name]['primary_proposition'],
                         "baton.holder equals 'A'")
        rule['fact_contract']['facts']['s0:post:baton.holder'] = {'proposition': "baton.holder equals 'B'"}
        raw['criteria'][name]['atomic_checks']['predicate']['components'][0]['source_quote'] = "baton.holder equals 'B'"
        with self.assertRaisesRegex(ValueError, 'exact criterion quote'):
            validate_checks(raw, criteria)

    def test_atomic_referent_changes_are_not_format_corrections(self):
        from evovideo_skill.verifier_facts import correction_semantic_changes
        initial = atomic()
        corrected = deepcopy(initial)
        corrected['atomic_checks']['referents']['evidence'] = 'Different actor assignment.'
        self.assertIn('atomic_checks.referents.evidence',
                      {c['path'] for c in correction_semantic_changes(initial, corrected)})

    def test_media_fit_uses_bounded_widths_without_dropping_timestamps(self):
        owner = type('Owner', (), {'profile': {'max_width': 1536, 'max_request_bytes': 1000}})()
        source = [('sample', {'mime': 'image/png', 'data': 'original'})]
        manifest = {'evaluation_view': {'sampled_frames': [{'source_timestamp_seconds': 1.25}]}}
        def compress(reviewer, evidence, original, width):
            self.assertEqual(evidence, source)
            self.assertEqual(original, manifest)
            new = deepcopy(original)
            new['evaluation_view']['sample_transport'] = {'width_cap': width}
            return [('sample', {'data': 'a' * {1536: 1100, 1152: 900, 768: 800}[width]})], new
        with patch('evovideo_skill.verifier_review.compress_review_samples', side_effect=compress) as encode:
            evidence, fitted = fit_review_samples(owner, source, manifest)
        self.assertEqual([c.args[-1] for c in encode.call_args_list], [1536, 1152, 768])
        self.assertEqual(fitted['evaluation_view']['sampled_frames'], manifest['evaluation_view']['sampled_frames'])
        self.assertEqual(fitted['evaluation_view']['sample_transport']['base64_media_bytes'], 800)

    def test_identity_unknown_cannot_turn_into_pass_or_fail(self):
        rule = {'x': {'judgment_contract': 'state-equality-v1', 'description': 'object on tray'}}
        for value in ('satisfied', 'violated'):
            with self.assertRaisesRegex(ValueError, 'contradicts atomic'):
                validate_checks({'criteria': {'x': atomic(value, 'unknown')}}, rule)
        raw = {'criteria': {'x': atomic('unknown', 'unknown')}}
        clean = validate_checks(raw, rule)
        self.assertNotIn('atomic_checks', clean['criteria']['x'])
        self.assertIn('atomic_checks', raw['criteria']['x'])

    def test_invented_clause_and_conjunction_rejected(self):
        rule = {'x': {'judgment_contract': 'state-equality-v1', 'description': 'object on tray'}}
        raw = {'criteria': {'x': atomic()}}
        raw['criteria']['x']['atomic_checks']['predicate']['components'][0]['source_quote'] = 'must be one meter away'
        with self.assertRaisesRegex(ValueError, 'exact criterion quote'):
            validate_checks(raw, rule)
        raw = {'criteria': {'x': atomic()}}
        raw['criteria']['x']['atomic_checks']['predicate']['status'] = 'supported'
        with self.assertRaisesRegex(ValueError, 'conjunction'):
            validate_checks(raw, rule)

    def test_reservations_survive_recreation_and_share_run_video_limits(self):
        with TemporaryDirectory() as tmp:
            cfg = options({'max_calls_per_criterion': 2, 'max_calls_per_video': 3, 'max_calls_per_run': 4,
                           'max_seconds_per_video': 2000})
            ReviewLedger(tmp, cfg, 'a', 'x').reserve()
            ReviewLedger(tmp, cfg, 'a', 'x').reserve()
            with self.assertRaises(ReviewBudgetExhausted):
                ReviewLedger(tmp, cfg, 'a', 'x').reserve()
            ReviewLedger(tmp, cfg, 'a', 'y').reserve()
            with self.assertRaises(ReviewBudgetExhausted):
                ReviewLedger(tmp, cfg, 'a', 'z').reserve()
            ReviewLedger(tmp, cfg, 'b', 'x').reserve()
            with self.assertRaises(ReviewBudgetExhausted):
                ReviewLedger(tmp, cfg, 'c', 'x').reserve()
            self.assertEqual(json.loads((Path(tmp) / 'auto_review_budget.json').read_text())['calls'], 4)

    def test_nas_enosys_fallback_preserves_budget_and_cleans_up(self):
        with TemporaryDirectory() as tmp, patch('evovideo_skill.h3_api.fcntl.flock',
                side_effect=OSError(errno.ENOSYS, 'Function not implemented')):
            cfg = options({'max_calls_per_run': 1})
            self.assertEqual(ReviewLedger(tmp, cfg, 'video', 'criterion').reserve(), 180)
            with self.assertRaises(ReviewBudgetExhausted):
                ReviewLedger(tmp, cfg, 'video', 'criterion').reserve()
            self.assertEqual(json.loads((Path(tmp) / 'auto_review_budget.json').read_text())['calls'], 1)
            self.assertFalse(list(Path(tmp).glob('*.lock.d')))

    def test_unrelated_lock_errors_propagate_without_reservation(self):
        with TemporaryDirectory() as tmp, patch('evovideo_skill.h3_api.fcntl.flock',
                side_effect=PermissionError(errno.EACCES, 'permission denied')):
            with self.assertRaises(PermissionError):
                ReviewLedger(tmp, options(), 'video', 'criterion').reserve()
            self.assertFalse((Path(tmp) / 'auto_review_budget.json').exists())

    def test_nas_processes_cannot_overspend_shared_budget(self):
        worker = """
import errno, sys, time
from unittest.mock import patch
import evovideo_skill.verifier_review as v
original = v.write_json
def slow_write(*args):
    time.sleep(.02)
    return original(*args)
config = v.options({'max_calls_per_run': 7, 'max_calls_per_video': 30,
                    'max_calls_per_criterion': 30, 'max_seconds_per_video': 10000})
count = 0
with patch('evovideo_skill.h3_api.fcntl.flock', side_effect=OSError(errno.ENOSYS, 'unsupported')), patch.object(v, 'write_json', slow_write):
    for i in range(10):
        try:
            v.ReviewLedger(sys.argv[1], config, 'shared-video', 'shared-criterion').reserve()
            count += 1
        except v.ReviewBudgetExhausted:
            pass
print(count)
"""
        with TemporaryDirectory() as tmp:
            jobs = [subprocess.Popen([sys.executable, '-c', worker, tmp], stdout=subprocess.PIPE,
                                     stderr=subprocess.PIPE, text=True) for _ in range(4)]
            try:
                replies = [p.communicate(timeout=20) for p in jobs]
                for p, (_, stderr) in zip(jobs, replies):
                    self.assertEqual(p.returncode, 0, stderr)
                self.assertEqual(sum(int(out.strip()) for out, _ in replies), 7)
                ledger = json.loads((Path(tmp) / 'auto_review_budget.json').read_text())
                self.assertEqual(ledger['calls'], 7)
                self.assertEqual(ledger['videos']['shared-video']['calls'], 7)
                self.assertFalse(list(Path(tmp).glob('*.lock.d')))
            finally:
                for p in jobs:
                    if p.poll() is None:
                        p.kill()
                        p.wait()

    def test_timeout_budget_is_reserved_before_work(self):
        with TemporaryDirectory() as tmp:
            cfg = options({'max_seconds_per_video': 200})
            ledger = ReviewLedger(tmp, cfg, 'a', 'x')
            self.assertEqual(ledger.reserve(), 180)
            self.assertEqual(ledger.reserve(), 20)
            with self.assertRaises(ReviewBudgetExhausted):
                ReviewLedger(tmp, cfg, 'a', 'y').reserve()

    def test_settlement_releases_time_but_never_refunds_calls(self):
        with TemporaryDirectory() as tmp:
            cfg = options({'max_seconds_per_video': 200, 'max_calls_per_criterion': 2})
            ledger = ReviewLedger(tmp, cfg, 'a', 'x')
            self.assertEqual(ledger.reserve('first'), 180)
            ledger.settle('first', 10)
            self.assertEqual(ledger.reserve('second'), 180)
            ledger.settle('second', 20)
            ledger.settle('first', 0)  # duplicate settlement must not change the total
            data = json.loads(ledger.path.read_text())
            self.assertEqual(data['calls'], 2)
            self.assertEqual(data['videos']['a']['reserved_seconds'], 30)
            self.assertEqual(data['videos']['a']['spent_seconds'], 30)
            with self.assertRaises(ReviewBudgetExhausted):
                ledger.reserve('third')
            self.assertEqual(ReviewLedger(tmp, cfg, 'a', 'y').reserve(), 170)

    def test_longer_transport_wait_cannot_expand_shared_review_budget(self):
        with TemporaryDirectory() as tmp:
            cfg = options({'max_seconds_per_video': 600})
            first = ReviewLedger(tmp, cfg, 'video', 'criterion-a')
            for value in (0, -1, True, 0.5, float('inf')):
                with self.assertRaises(ValueError):
                    first.reserve(timeout_seconds=value)
            self.assertFalse(first.path.exists())
            self.assertEqual(first.reserve('first', timeout_seconds=600), 600)
            second = ReviewLedger(tmp, cfg, 'video', 'criterion-b')
            with self.assertRaises(ReviewBudgetExhausted):
                second.reserve('other', timeout_seconds=600)
            first.settle('first', 220)
            self.assertEqual(second.reserve('remaining', timeout_seconds=600), 380)
            data = json.loads(first.path.read_text())
            self.assertEqual(data['calls'], 2)
            self.assertEqual(data['videos']['video']['reserved_seconds'], 600)
            # Reopening the ledger cannot erase an unfinished request's time.
            with self.assertRaises(ReviewBudgetExhausted):
                ReviewLedger(tmp, cfg, 'video', 'criterion-c').reserve(timeout_seconds=600)

    def test_settlement_keeps_other_workers_pending_time_and_rejects_wrong_owner(self):
        with TemporaryDirectory() as tmp:
            cfg = options({'max_seconds_per_video': 600})
            a, b = (ReviewLedger(tmp, cfg, 'video', name) for name in ('a', 'b'))
            a.reserve('first')
            b.reserve('pending-crash')
            with self.assertRaisesRegex(ValueError, 'duplicate'):
                a.reserve('first')
            with self.assertRaisesRegex(ValueError, 'unknown'):
                b.settle('first', 0)
            a.settle('first', 12)
            data = json.loads(a.path.read_text())
            self.assertEqual(data['calls'], 2)
            self.assertEqual(data['videos']['video']['reserved_seconds'], 192)
            self.assertEqual(data['videos']['video']['reservations']['pending-crash']['status'], 'pending')

    def test_settlement_charges_overruns_and_checks_elapsed_time(self):
        with TemporaryDirectory() as tmp:
            cfg = options({'max_seconds_per_video': 200})
            ledger = ReviewLedger(tmp, cfg, 'a', 'x')
            ledger.reserve('first')
            for value in (-1, float('nan'), float('inf')):
                with self.assertRaises(ValueError):
                    ledger.settle('first', value)
            ledger.settle('first', 201)
            with self.assertRaises(ReviewBudgetExhausted):
                ReviewLedger(tmp, cfg, 'a', 'y').reserve()

    def test_segment_disagreement_not_hidden_by_equal_global_scores(self):
        rows = [{'status': 'observed', 'score': .5, 'segments': [
            {'segment_id': 0, 'status': 'observed', 'score': value}]} for value in (0, 1)]
        self.assertTrue(uncertain(rows, .2))


class RunnerAbstentionTests(unittest.TestCase):
    def setUp(self):
        from test_conditioning_interactions import InteractionRunnerTests
        fixture = InteractionRunnerTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        self.runner = fixture.runner
        self.runner.config['unresolved_policy'] = 'continue'

    @staticmethod
    def pending():
        from evovideo_skill.conditioning_runner import EvidenceIncomplete
        return EvidenceIncomplete('disputed', {'verification': {'disagreement_criteria': ['state']}, 'seed': 42})

    def training_pending(self, task, graph, seed, episode):
        # Match the identity fields evaluate() durably attaches to abstentions.
        exc = self.pending()
        exc.details.update(task_id=task.task_id, graph_id=graph.graph_id, seed=seed,
                           episode=episode, evaluation_id=f'{task.task_id}/{graph.graph_id}/{seed}', video=None)
        raise exc

    def test_saved_abstention_keeps_partial_quality_cost_and_is_not_reexecuted(self):
        from evovideo_skill.conditioning_runner import EvidenceIncomplete
        original = self.runner.evolver.rollout
        def partial(*args, **kwargs):
            rollout = original(*args, **kwargs)
            rollout.artifact.metadata['vlm_evaluation'] = {
                'evaluation_status': 'needs_review', 'criterion_scores': {'known': .8},
                'verification_metadata': {'verifier_protocol': 'fixture', 'unobserved_criteria': ['hidden'],
                    'criterion_contracts': {'known': {'weight': 1}, 'hidden': {'weight': 1}},
                    'criterion_processing_states': {'known': 'measured', 'hidden': 'insufficient_evidence'}}}
            return rollout
        task = self.runner.dataset.train[0]
        args = (task, self.runner.baseline, self.runner.seeds[0], 'train/' + task.task_id)
        with patch.object(self.runner.evolver, 'rollout', side_effect=partial):
            with self.assertRaises(EvidenceIncomplete):
                self.runner.evaluate(*args)
        saved = json.loads(next((self.runner.root/'unobserved_evaluations').glob('*.json')).read_text())
        self.assertEqual(saved['evaluation']['criterion_scores'], {'known': .8})
        self.assertEqual(saved['evaluation_scorecard']['quality_bounds']['lower'], .4)
        self.assertIn('reserved_budget_delta', saved)
        self.assertIn('generation_cost', saved)
        with patch.object(self.runner.evolver, 'rollout', side_effect=AssertionError('regeneration')):
            with self.assertRaises(EvidenceIncomplete):
                self.runner.evaluate(*args)

    def test_parent_abstention_does_not_stop_or_learn_false_gain(self):
        with patch.object(self.runner, 'evaluate', side_effect=self.training_pending):
            self.runner.learn()
        self.assertTrue(self.runner.state['learned'])
        self.assertFalse(self.runner.memory.entries)
        summary = self.runner.evidence_exclusion_summary()
        self.assertEqual(summary['excluded_experiments'], 0)
        self.assertEqual(summary['partially_observed_experiments'], summary['reported_experiments'])
        with patch.object(self.runner, 'evaluate', side_effect=AssertionError('replay')):
            self.runner.learn()

    def test_anchor_abstention_keeps_complete_comparisons_to_parent(self):
        original = self.runner.evaluate
        count = 0
        def evaluate(*args):
            nonlocal count
            count += 1
            if count == len(self.runner.seeds) + 2:
                self.training_pending(*args)
            return original(*args)
        with patch.object(self.runner, 'evaluate', side_effect=evaluate):
            self.runner.learn()
        report = json.loads((self.runner.root / 'interactions/0000.json').read_text())
        self.assertEqual(report['status'], 'partial_evidence')
        self.assertIsNone(report['interaction'])
        self.assertEqual(set(report['comparisons_to_parent']), {'a', 'b', 'joint'})
        self.assertIsNone(report['partial_learning']['comparisons_to_parent']['anchor']['quality']['mean'])

    def test_validation_unknown_blocks_admission_without_stopping(self):
        self.runner.learn()
        with patch.object(self.runner, 'evaluate', side_effect=self.pending()):
            frozen = self.runner.validate_and_freeze()
        self.assertFalse(json.loads(frozen.read_text())['admitted_ids'])
        reports = json.loads((self.runner.root / 'validation_reports.json').read_text())
        self.assertTrue(any(r['unresolved_comparisons'] for r in reports))
        self.assertTrue(all(not r['accepted'] for r in reports))

    def test_all_test_pairs_unresolved_keep_denominator_and_no_gain(self):
        self.runner.learn()
        frozen = self.runner.validate_and_freeze()
        with patch.object(self.runner, 'evaluate', side_effect=self.pending()):
            result = self.runner.test(frozen)
        self.assertEqual(result['status'], 'complete_with_abstentions')
        self.assertEqual(result['coverage']['fraction'], 0)
        self.assertIsNone(result['heldout_gain'])
        self.assertEqual(result['quality_gain_bounds'], [-1, 1])
        self.assertEqual(len(result['unresolved_pairs']), len(self.runner.dataset.test) * len(self.runner.seeds))
        with patch.object(self.runner, 'evaluate', side_effect=AssertionError('replay')):
            self.assertEqual(self.runner.test(frozen)['coverage'], result['coverage'])

    def test_one_final_unknown_does_not_report_survivor_gain_as_heldout_gain(self):
        self.runner.learn()
        frozen = self.runner.validate_and_freeze()
        original = self.runner.final_score
        count = 0
        def assess(*args):
            nonlocal count
            count += 1
            if count == 1:
                raise self.pending()
            return original(*args)
        with patch.object(self.runner, 'final_score', side_effect=assess):
            result = self.runner.test(frozen)
        self.assertEqual(result['coverage']['unresolved_pairs'], 1)
        self.assertIsNone(result['heldout_gain'])
        self.assertIsNotNone(result['observed_pair_mean_delta'])
        self.assertEqual(result['coverage']['measured_pairs'] + 1, result['coverage']['planned_pairs'])

    def test_provider_failure_still_stops(self):
        from evovideo_skill.conditioning_runner import MeasurementUnavailable
        with patch.object(self.runner, 'evaluate', side_effect=MeasurementUnavailable('HTTP 403')):
            with self.assertRaises(MeasurementUnavailable):
                self.runner.learn()


@unittest.skipUnless(shutil.which('ffmpeg') and shutil.which('ffprobe'), 'requires ffmpeg')
class ReviewMediaTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.source = self.root / 'source.mp4'
        subprocess.run(['ffmpeg', '-v', 'error', '-y', '-f', 'lavfi', '-i',
                        'testsrc2=size=160x96:rate=8:duration=2', '-c:v', 'libx264', str(self.source)],
                       check=True, capture_output=True)
        self.profile = resolve_profiles({'verifier': {'runtime': {'auto_review': {'enabled': True}, 'fps': 2}}},
                                        RuntimeSettings(), require_keys=False)['runtime']
        self.owner = ConditioningVideoVerifier(self.profile, self.root / 'verifier')
        self.task = VideoTask(task_id='review', prompt='object on tray', duration_seconds=2)
        self.task.metadata['evaluation'] = {'x': {'description': 'object on tray', 'story_shot_index': 0,
            'temporal_grounding': 'original-timestamps-v1', 'judgment_contract': 'state-equality-v1'}}
        self.artifact = VideoArtifact('v', 'review', 'object on tray', 'generation', [], [],
                                      {'local_video_path': str(self.source)})
        self.subset = self.task.metadata['evaluation']
        self.folder = self.owner.root / 'judgments/digest'
        self.folder.mkdir(parents=True)

    def test_single_review_resolves_once_without_claiming_agreement_and_separates_cache(self):
        self.owner.profile['auto_review'].update(confirmations=1, max_calls_per_criterion=4)
        rows = {'x': [{'status': 'unobserved', 'score': None}]}
        with patch.object(ConditioningVideoVerifier, 'request', return_value={'criteria': {'x': atomic()}}) as call:
            audit = review_group(self.owner, self.task, self.artifact, {}, self.subset, rows,
                                 self.folder, 1, 'digest')
        self.assertEqual(call.call_count, 1)
        self.assertEqual(len(rows['x']), 1)
        self.assertEqual(rows['x'][0]['score'], 0)
        self.assertEqual(audit['x']['status'], 'resolved')
        self.assertEqual(audit['x']['confirmation_count'], 1)
        self.assertFalse(audit['x']['agreement_checked'])
        self.assertFalse(audit['x']['independent_model'])
        with patch.object(ConditioningVideoVerifier, 'request', side_effect=AssertionError('cached')):
            review_group(self.owner, self.task, self.artifact, {}, self.subset,
                         {'x': [{'status': 'unobserved'}]}, self.folder, 1, 'digest')
        # A different confirmation policy cannot reuse a single-review decision.
        self.owner.profile['auto_review']['confirmations'] = 2
        with patch.object(ConditioningVideoVerifier, 'request', return_value={'criteria': {'x': atomic()}}) as call:
            audit = review_group(self.owner, self.task, self.artifact, {}, self.subset,
                                 {'x': [{'status': 'unobserved'}]}, self.folder, 1, 'digest')
        self.assertEqual(call.call_count, 2)
        self.assertTrue(audit['x']['agreement_checked'])

    def test_single_review_uses_secondary_model_for_the_only_assessment(self):
        self.owner.profile['auto_review'].update(confirmations=1, secondary_model='alternate-model')
        models = []
        def request(instance, *args):
            models.append(instance.model)
            return {'criteria': {'x': atomic()}}
        with patch.object(ConditioningVideoVerifier, 'request', new=request):
            audit = review_group(self.owner, self.task, self.artifact, {}, self.subset,
                {'x': [{'status': 'unobserved'}]}, self.folder, 1, 'digest')
        self.assertEqual(models, ['alternate-model'])
        self.assertTrue(audit['x']['different_model_from_initial'])
        self.assertFalse(audit['x']['independent_model'])

    def test_single_review_unknown_abstains_without_extra_confirmation(self):
        self.owner.profile['auto_review'].update(confirmations=1, max_calls_per_criterion=2)
        rows = {'x': [{'status': 'unobserved', 'score': None}]}
        before = deepcopy(rows)
        with patch.object(ConditioningVideoVerifier, 'request', return_value={
                'criteria': {'x': atomic('unknown', 'unknown')}}) as call:
            audit = review_group(self.owner, self.task, self.artifact, {}, self.subset,
                                 rows, self.folder, 1, 'digest')
        self.assertEqual(call.call_count, 1)
        self.assertEqual(audit['x']['status'], 'abstained')
        self.assertEqual(rows, before)

    def test_single_review_allows_one_format_correction_without_second_confirmation(self):
        self.owner.profile['auto_review'].update(confirmations=1, max_calls_per_criterion=2)
        missing = atomic()
        missing.pop('atomic_checks')
        rows = {'x': [{'status': 'unobserved', 'score': None}]}
        with patch.object(ConditioningVideoVerifier, 'request', side_effect=[
                {'criteria': {'x': missing}}, {'criteria': {'x': atomic()}}]) as call:
            audit = review_group(self.owner, self.task, self.artifact, {}, self.subset,
                                 rows, self.folder, 1, 'digest')
        self.assertEqual(call.call_count, 2)
        self.assertEqual(audit['x']['status'], 'resolved')
        self.assertEqual(audit['x']['confirmation_count'], 1)
        self.assertEqual(json.loads((self.owner.root / 'auto_review_budget.json').read_text())['calls'], 2)

    def test_review_and_correction_follow_longer_transport_timeout(self):
        self.owner.profile['timeout_seconds'] = 600
        self.owner.profile['auto_review'].update(confirmations=1, max_calls_per_criterion=2)
        missing = atomic()
        missing.pop('atomic_checks')
        timeouts = []
        def request(instance, *args):
            timeouts.append(instance.profile['timeout_seconds'])
            return {'criteria': {'x': missing if len(timeouts) == 1 else atomic()}}
        with patch.object(ConditioningVideoVerifier, 'request', new=request):
            audit = review_group(self.owner, self.task, self.artifact, {}, self.subset,
                {'x': [{'status': 'unobserved', 'score': None}]}, self.folder, 1, 'digest')
        self.assertEqual(audit['x']['status'], 'resolved')
        self.assertEqual(len(timeouts), 2)
        self.assertTrue(all(180 < t <= 600 for t in timeouts), timeouts)
        ledger = json.loads((self.owner.root / 'auto_review_budget.json').read_text())
        self.assertEqual(ledger['calls'], 2)
        video = next(iter(ledger['videos'].values()))
        self.assertLessEqual(video['reserved_seconds'], 600)

    def test_enhanced_evidence_and_two_blind_agreeing_calls_resolve(self):
        calls = []
        def request(instance, prompt, evidence, operation):
            data = json.loads(prompt)
            calls.append(data)
            self.assertNotIn('initial_observations', prompt)
            self.assertNotIn('old-score-canary', prompt)
            view = data['evidence_manifest']['evaluation_view']
            self.assertEqual(len(view['sampled_frames']), 16)
            self.assertEqual(len(view['evidence_crops']), 8)
            self.assertGreaterEqual(len(evidence), 26)
            self.assertTrue(all(m['mime'].startswith('image/') for _, m in evidence))
            return {'criteria': {'x': atomic()}}
        rows = {'x': [{'status': 'unobserved', 'score': None, 'evidence': 'old-score-canary'}]}
        with patch.object(ConditioningVideoVerifier, 'request', new=request):
            audit = review_group(self.owner, self.task, self.artifact, {}, self.subset, rows,
                                 self.folder, 1, 'digest')
        self.assertEqual(len(calls), 2)
        self.assertEqual(audit['x']['status'], 'resolved')
        self.assertTrue(all(r['score'] == 0 for r in rows['x']))
        self.assertFalse(audit['x']['independent_model'])
        ledger = json.loads((self.owner.root / 'auto_review_budget.json').read_text())
        self.assertEqual(ledger['calls'], 2)
        with patch.object(ConditioningVideoVerifier, 'request', side_effect=AssertionError('replay')):
            review_group(self.owner, self.task, self.artifact, {}, self.subset,
                         {'x': [{'status': 'unobserved'}]}, self.folder, 1, 'digest')

    def test_six_second_high_resolution_review_fits_real_serialized_request(self):
        subprocess.run(['ffmpeg', '-v', 'error', '-y', '-f', 'lavfi', '-i',
            'testsrc2=size=1536x864:rate=8:duration=6,noise=alls=45:allf=u',
            '-c:v', 'libx264', '-crf', '20', str(self.source)], check=True, capture_output=True)
        before = self.source.read_bytes()
        self.task.duration_seconds = 6
        self.owner.profile.update(fps=8, max_width=1536)
        evidence, manifest = self.owner.evidence(self.task, self.artifact)
        evidence, manifest = self.owner.group_evidence(evidence, manifest, self.subset)
        original, original_manifest = self.owner.fixed_window_input(evidence, manifest)
        self.assertGreater(sum(len(m['data']) for _, m in original), 48_000_000)
        packed, packed_manifest = add_boundary_crops(self.owner, evidence, manifest)
        original_frames = original_manifest['evaluation_view']['sampled_frames']
        frames = packed_manifest['evaluation_view']['sampled_frames']
        self.assertEqual(len(frames), 48)
        self.assertEqual([f['source_timestamp_seconds'] for f in frames],
                         [f['source_timestamp_seconds'] for f in original_frames])
        labels = {f['media_label'] for f in frames}
        self.assertEqual(sum(m['mime'] == 'image/jpeg' for _, m in packed), 48)
        original_anchors = [(label, medium) for label, medium in original if label not in labels]
        self.assertTrue(all(item in packed for item in original_anchors))
        for frame, original_frame in zip(frames, original_frames):
            self.assertEqual(frame['original_image_hash'], original_frame['image_hash'])
            path = self.owner.root / 'media' / frame['media_file']
            from evovideo_skill.research_subgraphs import stable_hash
            self.assertEqual(stable_hash(path.read_bytes().hex()), frame['image_hash'])
        bodies = []
        def urlopen(request, **kwargs):
            bodies.append(request.data)
            return io.BytesIO(b'{"choices":[{"message":{"content":"{\\"criteria\\":{}}"}}]}')
        with patch.dict(os.environ, {self.owner.profile['api_key_env']: 'fixture'}), patch(
                'urllib.request.urlopen', side_effect=urlopen):
            self.owner.request(json.dumps({'evidence_manifest': packed_manifest}), packed, 'large-review')
        self.assertEqual(len(bodies), 1)
        self.assertLessEqual(len(bodies[0]), self.owner.profile['max_request_bytes'])
        self.assertEqual(self.source.read_bytes(), before)
        self.owner.profile['max_request_bytes'] = 1000
        with patch.dict(os.environ, {self.owner.profile['api_key_env']: 'fixture'}), patch(
                'urllib.request.urlopen') as http:
            from evovideo_skill.api_tools import VideoApiError
            with self.assertRaisesRegex(VideoApiError, 'request_bytes=.*limit=1000.*no request sent'):
                self.owner.request(json.dumps({'evidence_manifest': packed_manifest}), packed, 'too-large')
            http.assert_not_called()

    def test_missing_atomic_fields_are_corrected_in_both_response_routes(self):
        from test_conditioning_verifier import observed
        for scoped in (False, True):
            with self.subTest(scoped=scoped):
                owner = ConditioningVideoVerifier(self.profile, self.root / str(scoped))
                folder = owner.root / 'judgments/digest'
                folder.mkdir(parents=True)
                rule = self.subset if scoped else {'x': {'description': 'object on tray'}}
                calls = []
                def request(instance, prompt, evidence, operation):
                    payload = json.loads(prompt)
                    self.assertEqual(instance.response_contract_instructions, REVIEW_SYSTEM)
                    fields = payload['output_contract']['fields']['x']
                    self.assertIn('atomic_checks', fields['required'])
                    self.assertEqual(set(fields['atomic_checks']),
                        {'referents', 'visibility', 'predicate', 'temporal_scope'})
                    calls.append((payload, evidence, operation))
                    row = atomic() if scoped else {**observed(.25), 'atomic_checks': atomic()['atomic_checks']}
                    if payload.get('format_feedback', {}).get('mode') != 'fresh_evidence_reassessment':
                        row.pop('atomic_checks')
                    return {'criteria': {'x': row}}
                rows = {'x': [{'status': 'unobserved', 'score': None}]}
                with patch.object(ConditioningVideoVerifier, 'request', new=request):
                    audit = review_group(owner, self.task, self.artifact, {}, rule, rows, folder, 0, 'digest')
                self.assertEqual(audit['x']['status'], 'resolved')
                self.assertEqual(len(calls), 4)  # each of two blind reads needs one format correction
                for first, correction in ((calls[0], calls[1]), (calls[2], calls[3])):
                    self.assertNotIn('format_feedback', first[0])
                    self.assertEqual(correction[0]['format_feedback']['mode'], 'fresh_evidence_reassessment')
                    self.assertNotIn('previous_response', correction[0]['format_feedback'])
                    self.assertEqual(first[1], correction[1])
                ledger = json.loads((owner.root / 'auto_review_budget.json').read_text())
                self.assertEqual(ledger['calls'], 4)
                video = next(iter(ledger['videos'].values()))
                self.assertTrue(all(r['status'] == 'settled' for r in video['reservations'].values()))
                for p in folder.glob('auto_review/*/confirmation-*.request-*.json'):
                    saved = json.loads(p.read_text())
                    self.assertIn('atomic_review', saved)
                    self.assertIn('atomic_checks', saved['output_contract']['fields']['x']['required'])
                for p in folder.glob('auto_review/*/confirmation-*.raw.json'):
                    self.assertEqual('atomic_checks' in json.loads(p.read_text())['criteria']['x'],
                                     'correction-1' in p.name)

    def test_repeated_missing_atomic_fields_abstain_after_one_correction(self):
        row = atomic()
        row.pop('atomic_checks')
        rows = {'x': [{'status': 'unobserved', 'score': None}]}
        with patch.object(ConditioningVideoVerifier, 'request', return_value={'criteria': {'x': row}}) as request:
            audit = review_group(self.owner, self.task, self.artifact, {}, self.subset,
                rows, self.folder, 1, 'digest')
        self.assertEqual(request.call_count, 2)
        self.assertEqual(audit['x']['status'], 'abstained')
        self.assertIn('after one correction', audit['x']['errors'][0])
        self.assertIsNone(rows['x'][0]['score'])

    def test_atomic_contract_reaches_serialized_provider_system_and_body(self):
        requests = []
        def urlopen(request, **kwargs):
            body = json.loads(request.data)
            requests.append(body)
            self.assertIn(REVIEW_SYSTEM, body['messages'][0]['content'])
            payload = json.loads(body['messages'][1]['content'][0]['text'])
            self.assertIn('atomic_checks', payload['output_contract']['fields']['x']['required'])
            row = atomic()
            if len(requests) == 1:
                row.pop('atomic_checks')
            return io.BytesIO(json.dumps({'choices': [{'message': {
                'content': json.dumps({'criteria': {'x': row}})}}]}).encode())
        rows = {'x': [{'status': 'unobserved', 'score': None}]}
        with patch.dict(os.environ, {self.owner.profile['api_key_env']: 'unit-test-key'}), patch(
                'urllib.request.urlopen', side_effect=urlopen):
            audit = review_group(self.owner, self.task, self.artifact, {}, self.subset,
                rows, self.folder, 1, 'digest')
        self.assertEqual(len(requests), 3)
        self.assertEqual(audit['x']['status'], 'resolved')

    def test_correction_does_not_bypass_explicit_two_call_limit(self):
        self.owner.profile['auto_review']['max_calls_per_criterion'] = 2
        missing = atomic()
        missing.pop('atomic_checks')
        rows = {'x': [{'status': 'unobserved', 'score': None}]}
        with patch.object(ConditioningVideoVerifier, 'request', side_effect=[
                {'criteria': {'x': missing}}, {'criteria': {'x': atomic()}}]) as request:
            audit = review_group(self.owner, self.task, self.artifact, {}, self.subset,
                rows, self.folder, 1, 'digest')
        self.assertEqual(request.call_count, 2)
        self.assertEqual(audit['x']['status'], 'abstained')
        self.assertIn('budget exhausted', audit['x']['errors'][0])
        self.assertEqual(len(audit['x']['observations']), 1)
        self.assertIsNone(rows['x'][0]['score'])

    def test_opposite_confirmations_abstain_and_provider_error_propagates(self):
        rows = {'x': [{'status': 'unobserved', 'score': None}]}
        with patch.object(ConditioningVideoVerifier, 'request', side_effect=[
                {'criteria': {'x': atomic('violated')}}, {'criteria': {'x': atomic('satisfied')}}]):
            result = review_group(self.owner, self.task, self.artifact, {}, self.subset, rows,
                                  self.folder, 1, 'digest')
        self.assertEqual(result['x']['status'], 'abstained')
        self.assertIsNone(rows['x'][0]['score'])

    def test_provider_failure_stops_review_without_fabricated_decision(self):
        from evovideo_skill.api_tools import VideoApiError
        rows = {'x': [{'status': 'unobserved', 'score': None}]}
        with patch.object(ConditioningVideoVerifier, 'request', side_effect=VideoApiError('HTTP 403')):
            with self.assertRaises(VideoApiError):
                review_group(self.owner, self.task, self.artifact, {}, self.subset, rows,
                             self.folder, 1, 'digest')
        self.assertFalse(list(self.folder.glob('auto_review/*/decision.json')))
        self.assertEqual(json.loads((self.owner.root / 'auto_review_budget.json').read_text())['calls'], 1)

    def test_full_evaluate_resolves_only_unknown_metric_and_retains_known_scores(self):
        from test_conditioning_verifier import observed
        before = deepcopy(self.task.metadata)
        def request(instance, prompt, evidence, operation):
            payload = json.loads(prompt)
            if 'atomic_review' in payload:
                self.assertEqual(list(payload['criteria']), ['x'])
                return {'criteria': {'x': atomic()}}
            rows = {}
            for name, rule in payload['criteria'].items():
                if name == 'x':
                    rows[name] = {'confidence': .1, 'evidence': 'Object ambiguous.',
                        'assessment': {'outcome': 'unknown'}, 'evidence_refs': []}
                else:
                    rows[name] = observed(.8)
            return {'criteria': rows}
        with patch.object(ConditioningVideoVerifier, 'request', new=request):
            result = self.owner.evaluate(self.task, self.artifact)
        self.assertEqual(result['evaluation_status'], 'complete')
        self.assertEqual(result['criterion_scores']['x'], 0)
        self.assertEqual(result['identity_consistency_score'], .8)
        self.assertEqual(self.task.metadata, before)
        self.assertEqual(len(result['criterion_observations']['x']), 1)
        audits = result['verification_metadata']['auto_review']
        self.assertEqual(sum(a['status'] == 'resolved' for g in audits.values() for a in g.values()), 1)

    def test_full_evaluation_single_pass_reviews_only_unknown_and_caches_result(self):
        from test_conditioning_verifier import observed
        self.owner.profile['auto_review'].update(confirmations=1, max_calls_per_criterion=2)
        calls = []
        def request(instance, prompt, evidence, operation):
            payload = json.loads(prompt)
            calls.append((operation, payload))
            if 'atomic_review' in payload:
                self.assertEqual(list(payload['criteria']), ['x'])
                return {'criteria': {'x': atomic()}}
            return {'criteria': {name: ({'confidence': .1, 'evidence': 'Object ambiguous.',
                'assessment': {'outcome': 'unknown'}, 'evidence_refs': []} if name == 'x' else observed(.8))
                for name in payload['criteria']}}
        with patch.object(ConditioningVideoVerifier, 'request', new=request):
            result = self.owner.evaluate(self.task, self.artifact)
        initial = [op for op, payload in calls if 'atomic_review' not in payload]
        reviews = [op for op, payload in calls if 'atomic_review' in payload]
        self.assertTrue(initial)
        self.assertTrue(all(op.endswith('/0') for op in initial))
        self.assertEqual(len(reviews), 1)
        self.assertEqual(result['criterion_scores']['x'], 0)
        self.assertEqual(result['identity_consistency_score'], .8)
        self.assertEqual(len(result['criterion_observations']['x']), 1)
        policy = result['verification_metadata']['sampling_policy']
        self.assertEqual(policy['initial_repeats'], 1)
        self.assertFalse(policy['initial_repeat_agreement_measured'])
        self.assertEqual(policy['review_confirmations'], 1)
        with patch.object(ConditioningVideoVerifier, 'request', side_effect=AssertionError('cached')):
            cached = self.owner.evaluate(self.task, self.artifact)
        self.assertEqual(result, cached)

    def test_source_mutation_is_not_an_abstention(self):
        from evovideo_skill.conditioning_verifier import VerifierEvidenceError
        with self.assertRaises(VerifierEvidenceError):
            review_group(self.owner, self.task, self.artifact, {}, self.subset,
                {'x': [{'status': 'unobserved'}]}, self.folder, 1, 'digest', 'wrong-hash')

    def test_crop_catalog_provenance_and_source_unchanged(self):
        from evovideo_skill.scoped_judgment import evidence_catalog
        before = self.source.read_bytes()
        evidence, manifest = self.owner.evidence(self.task, self.artifact)
        evidence, manifest = self.owner.group_evidence(evidence, manifest, self.subset)
        evidence, manifest = add_boundary_crops(self.owner, evidence, manifest)
        catalog = evidence_catalog(manifest, self.subset['x'])
        crop = catalog['s0:last:crop0']['frames'][0]
        self.assertEqual(crop['source_timestamp_seconds'], 1.875)
        self.assertEqual(crop['parent_dimensions'], [160, 96])
        self.assertEqual(self.source.read_bytes(), before)
        self.assertEqual(crop['parent_image_hash'], catalog['s0:last']['frames'][0]['image_hash'])


if __name__ == '__main__':
    unittest.main()
