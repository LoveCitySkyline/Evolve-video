from copy import deepcopy
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from evovideo_skill import conditioning_evidence as evidence
from evovideo_skill import conditioning_partial as partial
from evovideo_skill.conditioning_search import SignedInteractionGraph
from evovideo_skill.conditioning_continuation import prepare, repair_import, restore_import_model
from evovideo_skill.conditioning_protocol import code_fingerprint
from evovideo_skill.conditioning_runner import ConditioningRunner, EvidenceIncomplete
from evovideo_skill.research_protocol import write_json, decode_graph
from evovideo_skill.research_subgraphs import stable_hash
from test_conditioning_partial import record
import test_conditioning_graph_search as harness


def cell(score, action, cost=3, unknown=False):
    rows = [record(s, score, .8, action, cost) for s in [42, 123, 456]]
    for row in rows:
        row['criterion_scores']['axis.action'] = action
        row['criterion_scores']['axis.identity'] = .8
        if unknown:
            row.update(status='evidence_incomplete', score=None)
    return rows


class DimensionEvidenceTests(unittest.TestCase):
    def setUp(self):
        harness.SearchTests.setUp(self)
        self.config['evaluation_seeds'] = [42, 123, 456]
        self.before = cell(.5, .5, unknown=True)
        self.context = harness.context_view(self.task, self.before)
        self.desc = {k: harness.factor_descriptor(self.task, self.anchor, v, self.context) for k, v in self.graphs.items()}

    def pool(self):
        return harness.SearchTests.pool(self)

    def learn(self, graph, action=.1, cost=3, event='factorial/0'):
        cells = {'anchor': self.before, 'a': cell(.5, .5), 'b': cell(.5, .5),
                 'joint': cell(.5, action, cost, unknown=True)}
        packet = partial.experiment('task', [42,123,456], self.before, cells)
        evidence.observe(graph, self.task, {k: self.desc[k] for k in ('a','b')}, packet,
            {k: harness.strategy(k) for k in ('a','b','joint')},
            {'a': self.graphs['a'], 'b': self.graphs['b'], 'joint': self.graphs['a']}, event)
        return packet

    def test_unknown_reward_learns_metrics_cost_and_changes_search_choice(self):
        graph = SignedInteractionGraph()
        self.assertEqual(harness.SearchTests.select(self, graph)[1]['selected_pair'], 'a+b')
        self.learn(graph, action=.1, cost=4)
        rows = evidence.retrieve(graph, self.task, 10)
        joint = next(r for r in rows if r['strategy']['name'] == 'joint')
        self.assertIsNone(joint['evidence']['quality']['mean'])
        self.assertAlmostEqual(joint['evidence']['measured_metric_gains']['axis.action'], -.4)
        self.assertEqual(joint['evidence']['cost']['calls'], 1)
        self.assertFalse(joint['admitted'])
        chosen, audit, _ = harness.SearchTests.select(self, graph)
        self.assertNotEqual(audit['selected_pair'], 'a+b')
        row = next(r for r in audit['ranked_pairs'] if r['pair_id']=='a+b')
        self.assertLess(row['dimension_acquisition']['index'], 0)
        self.assertEqual(row['dimension_evidence']['basis'], 'direct_joint')
        self.assertIsNone(row['dimension_evidence']['quality']['mean'])
        self.assertEqual(len(graph.data['nodes']), 2)
        view = graph.view(self.options)
        self.assertIsNone(view['nodes'][0]['mean'])

    def test_repeated_cached_comparison_does_not_create_new_support(self):
        graph = SignedInteractionGraph()
        self.learn(graph)
        first = evidence.predict(graph, [self.desc['a'], self.desc['b']], self.options)
        self.learn(graph, event='factorial/99')
        after = evidence.predict(graph, [self.desc['a'], self.desc['b']], self.options)
        self.assertEqual(first, after)

    def test_gains_and_partial_interaction_retained_without_admission(self):
        graph = SignedInteractionGraph()
        self.learn(graph, action=.9)
        result = evidence.predict(graph, [self.desc['a'],self.desc['b']], self.options)
        self.assertAlmostEqual(result['metrics']['axis.action']['mean'], .4)
        edge = next(iter(graph.data['edges'].values()))
        summary = evidence.summarize(edge['bounded_observations'])
        self.assertAlmostEqual(summary['metrics']['axis.action']['mean'], .4)
        self.assertIsNone(summary['quality']['mean'])
        self.assertFalse(summary['selection_eligible'])
        self.assertGreater(evidence.acquisition(result,self.config)['index'], 0)

    def test_task_balancing_missing_dimensions_and_idempotence(self):
        graph = SignedInteractionGraph()
        self.learn(graph)
        snapshot = deepcopy(graph.data)
        self.learn(graph)
        self.assertEqual(graph.data, snapshot)
        observations = deepcopy(next(iter(graph.data['nodes'].values()))['bounded_observations'])
        other = deepcopy(observations['factorial/0'])
        other['task_id'] = 'another'
        other.pop('sample_id', None)
        other['effect']['metrics'].pop('axis.action')
        observations['factorial/1'] = other
        summary = evidence.summarize(observations)
        self.assertIsNone(summary['metrics']['axis.action']['mean'])
        self.assertLess(summary['metrics']['axis.action']['lower'], 0)
        self.assertGreater(summary['metrics']['axis.action']['upper'], 0)
        for i in range(2, 20):
            observations[f'factorial/{i}'] = deepcopy(other)
        self.assertEqual(evidence.summarize(observations)['metrics']['axis.action'], summary['metrics']['axis.action'] | {
            'planned_seed_pairs': 60})

    def test_evidence_survives_changed_parent_coverage_without_scope_leak(self):
        graph = SignedInteractionGraph()
        self.learn(graph)
        descriptors = deepcopy([self.desc['a'], self.desc['b']])
        for d in descriptors:
            d['context']['failed_criteria'] = ['new_unknown']
            d['factor_id'] += 'different'
        self.assertIsNotNone(evidence.predict(graph, descriptors, self.options))
        for d in descriptors:
            d['context']['mode'] = 'different'
            d['transfer_id'] = 'different'
        self.assertIsNone(evidence.predict(graph, descriptors, self.options))
        bad = deepcopy(self.task)
        bad.metadata['task_family'] = 'foreign'
        self.assertEqual(evidence.retrieve(graph, bad, 4), [])
        with self.assertRaises(ValueError):
            self.learn(graph, event='test/0')

    def test_raw_dimensions_influence_search_without_duplicate_votes(self):
        p = {'quality': {'mean': None, 'lower': -1., 'upper': 1.},
             'metrics': {'a': {'mean': .2, 'lower': .2, 'upper': .2},
                         'b': {'mean': None, 'lower': -1., 'upper': 1.}}}
        first = evidence.acquisition(p, self.config)
        p['metrics']['a'] = {'mean': .8, 'lower': .8, 'upper': .8}
        better = evidence.acquisition(p, self.config)
        self.assertGreater(better['index'], first['index'])
        p['metrics']['duplicate_a'] = deepcopy(p['metrics']['a'])
        self.assertEqual(evidence.acquisition(p, self.config)['index'], better['index'])
        self.assertIsNone(p['metrics']['b']['mean'])

    def test_partial_learning_does_not_relax_hard_budget(self):
        graph = SignedInteractionGraph()
        self.learn(graph, action=1)
        chosen, _, _ = harness.SearchTests.select(self, graph, remaining={'calls': 0, 'seconds': 0})
        self.assertIsNone(chosen)
        self.config['bargaining'] = {'enabled': True, 'max_call_ratio': .5, 'max_second_ratio': .5,
                                     'ideal_call_ratio': .25, 'ideal_second_ratio': .25}
        chosen, audit, _ = harness.SearchTests.select(self, graph)
        self.assertIsNone(chosen)
        self.assertTrue(any('deployment cost limits' in r['error'] for r in audit['rejected_pairs']))


class ContinuationTests(unittest.TestCase):
    def setUp(self):
        harness.ActiveRunnerTests.setUp(self)
        self.config['unresolved_policy'] = 'continue'
        # The persisted protocol must contain the effective policy.
        self.runner = ConditioningRunner(self.dataset, self.ev, self.planner, self.root/'source',
                                         self.config, {'provider':'local-fake', 'code_hash':'source-code-v1'})
        self.runner.protocol.pop('dimension_learning_protocol')
        self.runner.protocol_hash = stable_hash(self.runner.protocol)
        self.runner.state['protocol_hash'] = self.runner.protocol_hash
        write_json(self.runner.root/'protocol.json', self.runner.protocol)
        self.runner.save()
        original = self.ev.rollout
        def partial_rollout(task, graph, **kwargs):
            r = original(task, graph, **kwargs)
            r.artifact.metadata['vlm_evaluation'] = {
                'criterion_scores': {'identity': .8},
                'verification_metadata': {'verifier_protocol': 'fixture'}}
            if task.metadata['evaluation_seed'] == 42:
                r.artifact.metadata['vlm_evaluation'].update(evaluation_status='needs_review')
                r.artifact.metadata['vlm_evaluation']['verification_metadata'].update(
                    unobserved_criteria=['action'], disagreement_criteria=[], scope_issues={})
            return r
        with patch.object(self.ev, 'rollout', side_effect=partial_rollout):
            self.runner.learn()
        # Emulate the installed predecessor: no dimensional bank in the old checkpoint.
        protocol = json.loads((self.runner.root/'protocol.json').read_text())
        protocol.pop('dimension_learning_protocol', None)
        state = json.loads((self.runner.root/'checkpoint.json').read_text())
        state['protocol_hash'] = stable_hash(protocol)
        state['signed_interaction_graph'] = SignedInteractionGraph().data
        write_json(self.runner.root/'protocol.json', protocol)
        write_json(self.runner.root/'checkpoint.json', state)
        self.config['max_searches'] = 3

    @staticmethod
    def signature():
        return {'provider': 'local-fake', 'code_hash': code_fingerprint()}

    def make_runner(self):
        return harness.ActiveRunnerTests.make_runner(self)

    def test_offline_import_preserves_budget_scores_and_unknown_cache(self):
        source = self.runner.root
        original = {str(p):p.read_bytes() for p in source.rglob('*.json')}
        dest = self.root/'continuation'
        review_budget = {'calls': 19, 'videos': {}}
        write_json(source/'verifier/auto_review_budget.json', review_budget)
        with patch.object(self.ev, 'rollout', side_effect=AssertionError('no paid calls')):
            audit = prepare(source, dest, self.config, self.dataset)
            resumed = ConditioningRunner(self.dataset, self.ev, self.planner, dest, self.config, self.signature())
            self.assertEqual(audit['generation_calls'], 0)
            self.assertEqual(resumed.state['ledger'], self.runner.state['ledger'])
            self.assertGreater(audit['exploration_strategy_count'], 0)
            self.assertEqual(resumed.memory.entries, {})
            self.assertEqual(resumed.state['admitted_ids'], [])
            self.assertEqual(resumed.state['interaction_cursor']['next_index'], 2)
            self.assertEqual(json.loads((dest/'verifier/auto_review_budget.json').read_text()), review_budget)
            for task in self.dataset.train[:2]:
                # Reuse the inherited baseline observations, not a new verifier draw.
                with self.assertRaises(EvidenceIncomplete):
                    resumed.evaluate(task, resumed.baseline, 42, 'train/'+task.task_id)
                self.assertEqual(resumed.evaluate(task, resumed.baseline,123,'train/'+task.task_id)['status'], 'ok')
            self.assertEqual(resumed.state['ledger'], self.runner.state['ledger'])
        for path, data in original.items():
            self.assertEqual(Path(path).read_bytes(), data)
        self.assertEqual(len(json.loads((dest/'exploration_strategy_memory.json').read_text())['entries']),
                         audit['exploration_strategy_count'])

    def test_imported_learning_reaches_next_proposal_and_pair_ranking(self):
        dest = self.root/'continuation'
        prepare(self.runner.root, dest, self.config, self.dataset)
        resumed = ConditioningRunner(self.dataset,self.ev,self.planner,dest,self.config,self.signature())
        task = self.dataset.train[0]
        with patch.object(self.ev, 'rollout', side_effect=AssertionError('reuse old evidence')):
            records = resumed.training_records(task,resumed.baseline,'train/'+task.task_id,True)
        with patch.object(self.planner,'propose',wraps=self.planner.propose) as call:
            proposal = resumed.propose(task,resumed.baseline,records,[], 'factorial/2', experiment=True)
        self.assertIsNotNone(proposal)
        self.assertTrue(call.call_args.args[0]['dimension_strategy_memory'])
        self.assertTrue(any(r.get('dimension_acquisition') for r in resumed.active_selection['audit']['ranked_pairs']))
        self.assertEqual(resumed.memory.entries,{})
        self.assertEqual(resumed.state['admitted_ids'],[])

    def test_imported_node_cache_keeps_spent_generation_budget(self):
        dest = self.root/'continuation'
        prepare(self.runner.root, dest, self.config, self.dataset)
        resumed = ConditioningRunner(self.dataset,self.ev,self.planner,dest,self.config,self.signature())
        resumed.state['inherited_training_cache'] = {}  # exercise node replay separately
        task = self.dataset.train[0]
        before = deepcopy(resumed.state['ledger'])
        row = resumed.evaluate(task,resumed.baseline,123,'train/'+task.task_id)
        self.assertEqual(row['reserved_budget_delta']['calls'], 0)
        self.assertEqual(resumed.state['ledger'], before)
        self.assertTrue(row['reused_nodes'])

    def test_changed_budget_seed_or_asset_contract_rejected(self):
        for field, value in [('max_generation_calls',999), ('evaluation_seeds',[42]), ('max_metric_regression',1)]:
            cfg = deepcopy(self.config); cfg[field] = value
            with self.assertRaises(ValueError):
                prepare(self.runner.root, self.root/field, cfg, self.dataset)
        dataset = deepcopy(self.dataset)
        dataset.train[0].prompt = 'changed'
        with self.assertRaisesRegex(ValueError, 'split, rubric'):
            prepare(self.runner.root, self.root/'changed', self.config, dataset)

    def test_tampered_import_and_changed_runtime_cannot_be_reused(self):
        dest = self.root/'continuation'
        prepare(self.runner.root, dest, self.config, self.dataset)
        with self.assertRaisesRegex(ValueError, 'protocol/assets changed'):
            ConditioningRunner(self.dataset,self.ev,self.planner,dest,self.config,{'provider':'other'})
        resumed = ConditioningRunner(self.dataset,self.ev,self.planner,dest,self.config,self.signature())
        task = self.dataset.train[0]
        from evovideo_skill.conditioning_continuation import cache_key
        alias = resumed.state['inherited_training_cache'][cache_key(task.task_id,resumed.baseline,123,'train/'+task.task_id)]
        path = dest/alias['path']; path.write_text(path.read_text()+' ')
        with patch.object(self.ev, 'rollout', side_effect=AssertionError('no regeneration')):
            with self.assertRaisesRegex(RuntimeError, 'observation changed'):
                resumed.evaluate(task,resumed.baseline,123,'train/'+task.task_id)

    def legacy_import(self):
        dest = self.root/'continuation'
        prepare(self.runner.root, dest, self.config, self.dataset)
        protocol = json.loads((dest/'protocol.json').read_text())
        protocol['signature']['code_hash'] = 'source-code-v1'
        state = json.loads((dest/'checkpoint.json').read_text())
        state['protocol_hash'] = stable_hash(protocol)
        state.pop('inherited_node_namespaces', None)
        write_json(dest/'protocol.json', protocol)
        write_json(dest/'checkpoint.json', state)
        return dest

    def test_production_code_identity_migrates_but_old_observations_stay_original(self):
        dest = self.root/'continuation'
        audit = prepare(self.runner.root,dest,self.config,self.dataset)
        protocol = json.loads((dest/'protocol.json').read_text())
        self.assertEqual(protocol['signature']['code_hash'], code_fingerprint())
        self.assertEqual(audit['code_migration']['source_code_hash'], 'source-code-v1')
        resumed = ConditioningRunner(self.dataset,self.ev,self.planner,dest,self.config,self.signature())
        with patch.object(self.ev, 'rollout', side_effect=AssertionError('no paid calls')):
            resumed.evaluate(self.dataset.train[0],resumed.baseline,123,'train/'+self.dataset.train[0].task_id)
        self.assertEqual(json.loads((self.runner.root/'protocol.json').read_text())['signature']['code_hash'],
                         'source-code-v1')

    def test_legacy_import_repair_same_directory_no_budget_reset_idempotent(self):
        dest = self.legacy_import()
        old_state = json.loads((dest/'checkpoint.json').read_text())
        with patch.object(self.ev,'rollout',side_effect=AssertionError('no paid calls')):
            result = repair_import(dest,self.dataset)
            self.assertEqual(result['changed_fields'], ['signature.code_hash'])
            resumed = ConditioningRunner(self.dataset,self.ev,self.planner,dest,self.config,self.signature())
            self.assertEqual(resumed.state['ledger'],old_state['ledger'])
            self.assertEqual(resumed.state['interaction_cursor'],old_state['interaction_cursor'])
            self.assertEqual(repair_import(dest,self.dataset)['changed_fields'], [])
        self.assertTrue((dest/'import_repair_backup/checkpoint.json').exists())
        self.assertEqual(json.loads((dest/'import_repair_backup/checkpoint.json').read_text()),old_state)

    def test_repair_rejects_new_progress_and_new_observations(self):
        dest = self.legacy_import()
        saved = (dest/'checkpoint.json').read_bytes()
        state = json.loads(saved)
        state['planner_requests'] += 1
        write_json(dest/'checkpoint.json',state)
        with self.assertRaisesRegex(ValueError,'training progress'):
            repair_import(dest,self.dataset)
        (dest/'checkpoint.json').write_bytes(saved)
        write_json(dest/'evaluations/new.json',{'status':'ok'})
        with self.assertRaisesRegex(ValueError,'contents changed'):
            repair_import(dest,self.dataset)
        self.assertFalse((dest/'import_repair.json').exists())

    def test_repair_rejects_changed_signature_and_review_spending(self):
        dest = self.legacy_import()
        protocol = json.loads((dest/'protocol.json').read_text())
        state = json.loads((dest/'checkpoint.json').read_text())
        protocol['signature']['provider'] = 'other'
        state['protocol_hash'] = stable_hash(protocol)
        write_json(dest/'protocol.json',protocol)
        write_json(dest/'checkpoint.json',state)
        with self.assertRaisesRegex(ValueError,'only migrate code identity'):
            repair_import(dest,self.dataset)
        protocol['signature']['provider'] = 'local-fake'
        state['protocol_hash'] = stable_hash(protocol)
        write_json(dest/'protocol.json',protocol)
        write_json(dest/'checkpoint.json',state)
        write_json(dest/'verifier/auto_review_budget.json',{'calls':1})
        with self.assertRaisesRegex(ValueError,'review budget changed'):
            repair_import(dest,self.dataset)

    def test_mismatch_report_names_fields_and_never_rewrites_checkpoint(self):
        dest = self.legacy_import()
        saved = (dest/'checkpoint.json').read_bytes()
        signature = self.signature()
        signature['planner'] = {'secret_key':'not-for-diagnostics'}
        with self.assertRaisesRegex(ValueError,'signature.code_hash'):
            ConditioningRunner(self.dataset,self.ev,self.planner,dest,self.config,signature)
        report = (dest/'protocol_mismatch.json').read_text()
        self.assertNotIn('not-for-diagnostics',report)
        self.assertEqual((dest/'checkpoint.json').read_bytes(),saved)

    def test_explicit_model_restoration_does_not_restore_permissions(self):
        import os
        dest = self.legacy_import()
        protocol = json.loads((dest/'protocol.json').read_text())
        protocol['signature']['planner'] = {'codex_exec': {'model':'saved-model', 'sandbox':'danger-full-access'}}
        state = json.loads((dest/'checkpoint.json').read_text())
        state['protocol_hash'] = stable_hash(protocol)
        write_json(dest/'protocol.json',protocol)
        write_json(dest/'checkpoint.json',state)
        with patch.dict(os.environ, {'CODEX_TOOL_MODEL':'wrong-model','CODEX_TOOL_SANDBOX':'read-only'}):
            self.assertEqual(restore_import_model(dest),'saved-model')
            self.assertEqual(os.environ['CODEX_TOOL_MODEL'],'saved-model')
            self.assertEqual(os.environ['CODEX_TOOL_SANDBOX'],'read-only')
        state['protocol_hash'] = 'bad'
        write_json(dest/'checkpoint.json',state)
        with self.assertRaisesRegex(ValueError,'matching audited'):
            restore_import_model(dest)


class ContinuationCliTests(unittest.TestCase):
    def test_real_cli_signature_prepare_repair_and_resume_without_paid_calls(self):
        import contextlib
        import io
        import os
        import sys
        from tempfile import TemporaryDirectory
        from evovideo_skill import conditioning_runner as runner
        from evovideo_skill.runtime import build_runtime
        from evovideo_skill.benchmarks import BenchmarkSuite
        from evovideo_skill.evolution_data import stratified_task_split
        with TemporaryDirectory() as tmp, patch.dict(os.environ, {}, clear=True), contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            config = json.loads((harness.ROOT/'configs/conditioning_graph_search_smoke.json').read_text())
            config['task_file'] = str(harness.ROOT/config['task_file'])
            source = root/'source'
            config['output_dir'] = str(source)
            cfg = root/'config.json'
            write_json(cfg,config)
            def run(args):
                with patch.object(sys,'argv',['conditioning_runner',*args]), patch.object(
                        runner,'build_runtime',side_effect=AssertionError('smoke must not call real tools')):
                    runner.main()
            with patch.object(runner,'code_fingerprint',return_value='old-source-code'):
                run(['--config',str(cfg),'--smoke','--phase','learn'])
            old_protocol = json.loads((source/'protocol.json').read_text())
            old_state = json.loads((source/'checkpoint.json').read_text())
            config = {**old_protocol['config'],'runtime':config['runtime'],'max_searches':3}
            dataset = stratified_task_split(BenchmarkSuite.from_file(config['task_file']).tasks)
            dest = root/'import'
            prepare(source,dest,config,dataset)
            prepared_config = json.loads((dest/'continuation_config.json').read_text())
            self.assertEqual(prepared_config['runtime'], old_protocol['signature']['runtime'] | {
                k:v for k,v in config['runtime'].items() if k not in old_protocol['signature']['runtime']})
            # Simulate precisely the predecessor import: stale source code hash.
            p = json.loads((dest/'protocol.json').read_text())
            p['signature']['code_hash'] = 'old-source-code'
            s = json.loads((dest/'checkpoint.json').read_text())
            s['protocol_hash'] = stable_hash(p)
            s.pop('inherited_node_namespaces',None)
            write_json(dest/'protocol.json',p)
            write_json(dest/'checkpoint.json',s)
            args = ['--config',str(dest/'continuation_config.json'),'--output-dir',str(dest),
                    '--smoke','--phase','learn','--continue']
            with self.assertRaisesRegex(ValueError,'signature.code_hash'):
                run(args)
            repair_import(dest,dataset)
            run(args)
            result = json.loads((dest/'checkpoint.json').read_text())
            self.assertTrue(result['learned'])
            self.assertEqual(result['ledger']['max_calls'],old_state['ledger']['max_calls'])
            self.assertGreaterEqual(result['ledger']['reserved_calls'],old_state['ledger']['reserved_calls'])
            self.assertEqual(result['protocol_hash'],stable_hash(json.loads((dest/'protocol.json').read_text())))


if __name__ == '__main__':
    unittest.main()
