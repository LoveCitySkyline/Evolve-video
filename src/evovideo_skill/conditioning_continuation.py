"""Offline, audited continuation of completed training with the same total budget."""
from copy import deepcopy
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

from evovideo_skill import conditioning_evidence as dimensional
from evovideo_skill import conditioning_partial as partial
from evovideo_skill.conditioning_cache import material_hashes
from evovideo_skill.conditioning_protocol import code_fingerprint, changed_fields
from evovideo_skill.conditioning_search import SignedInteractionGraph, context_view, factor_descriptor
from evovideo_skill.research_protocol import decode_graph, write_json, graph_payload
from evovideo_skill.research_subgraphs import stable_hash


def cache_key(task_id, graph, seed, episode):
    return stable_hash([task_id, graph_payload(graph), seed, episode])


def prepare(source, destination, config, dataset):
    """Only max_searches may change; checkpoints, observations and budgets persist.

    Does not issue model calls or alter the source. A new directory is atomically
    published only after all imported records and media have passed validation.
    """
    from evovideo_skill.conditioning_runner import validate_config
    from evovideo_skill.story_contracts import prepare_story_task
    from evovideo_skill.conditioning_workspace import VERSION as WORKSPACE_VERSION
    source, destination = Path(source).resolve(), Path(destination).resolve()
    if source == destination or source in destination.parents or destination in source.parents:
        raise ValueError('continuation must use a separate sibling output directory')
    if destination.exists() and any(destination.iterdir()):
        raise ValueError('continuation output directory must be empty')
    validate_config(config)
    sources = {}
    def read(path):
        data = path.read_bytes()
        sources[str(path.relative_to(source))] = hashlib.sha256(data).hexdigest()
        return json.loads(data)
    old_protocol = read(source / 'protocol.json')
    state = read(source / 'checkpoint.json')
    if state['protocol_hash'] != stable_hash(old_protocol) or not state.get('learned'):
        raise ValueError('source must be a completed training run with a matching checkpoint')
    if old_protocol.get('partial_learning_protocol') != partial.VERSION or old_protocol.get('workspace_protocol') != WORKSPACE_VERSION:
        raise ValueError('unsupported source evidence/workspace protocol')
    if old_protocol.get('dimension_learning_protocol') not in (None, dimensional.VERSION):
        raise ValueError('unsupported source dimension learning protocol')
    old_config = old_protocol['config']
    cfg = {k: v for k, v in config.items() if k not in {'output_dir', 'runtime'}}
    if {k: v for k, v in cfg.items() if k != 'max_searches'} != {k: v for k, v in old_config.items() if k != 'max_searches'}:
        raise ValueError('continuation can change only max_searches; budgets, seeds, split and admission remain fixed')
    if cfg['search_mode'] != 'factorial' or cfg['max_searches'] < old_config['max_searches']:
        raise ValueError('continuation requires factorial mode and a nondecreasing search count')
    for group in (dataset.train, dataset.validation, dataset.test):
        for task in group:
            prepare_story_task(task)
    tasks_all = [asdict(t) for group in (dataset.train, dataset.validation, dataset.test) for t in group]
    if stable_hash(tasks_all) != old_protocol['dataset_hash'] or material_hashes(tasks_all) != old_protocol['asset_hashes']:
        raise ValueError('task split, rubric or source assets changed; cannot import training evidence')
    ledger = state['ledger']
    if ledger['max_calls'] != cfg['max_generation_calls'] or ledger['max_seconds'] != cfg['max_generated_seconds']:
        raise ValueError('source ledger limits do not match the fixed budget')
    if not (0 <= ledger['reserved_calls'] <= ledger['max_calls'] and 0 <= ledger['reserved_seconds'] <= ledger['max_seconds']):
        raise ValueError('invalid source budget ledger')
    tasks = {t.task_id: t for t in dataset.train}
    records, aliases, paths, record_paths, record_keys = {}, {}, [], {}, set()
    for folder in ('evaluations', 'unobserved_evaluations'):
        for path in sorted((source / folder).glob('*.json')):
            row = read(path)
            # Only training measurements can update training evidence.
            if row.get('episode') != 'train/' + str(row.get('task_id')):
                continue
            if row['task_id'] not in tasks or row.get('status') not in ('ok', 'evidence_incomplete'):
                raise ValueError('invalid or out-of-split training observation')
            ident = row['evaluation_id']
            if ident != path.stem or ident in records or row['seed'] not in cfg['evaluation_seeds']:
                raise ValueError('duplicate identity or unplanned seed')
            files = row.get('files') if row['status'] == 'ok' else row.get('video_files')
            if files is None or files != material_hashes(list(files)):
                raise ValueError('saved media changed or missing: ' + ident)
            if old_protocol['signature'].get('provider') == 'local-h3' and not files:
                raise ValueError('real H3 observation has no verified media')
            key = (row['task_id'], row['graph_id'], row['seed'], row['episode'])
            if key in record_keys:
                raise ValueError('ambiguous task/graph/seed cache; no survivor selection')
            relative = str(path.relative_to(source))
            record_keys.add(key)
            record_paths[ident] = {'path': relative, 'sha256': sources[relative]}
            paths.append(path)
            records[ident] = partial.partial_record(row, tasks[row['task_id']].metadata.get('evaluation', {})) if row['status'] == 'evidence_incomplete' else row
    graph = SignedInteractionGraph(state.get('signed_interaction_graph'))
    reports = []
    for path in sorted((source / 'interactions').glob('*.json')):
        report = read(path)
        if report['task_id'] not in tasks:
            raise ValueError('non-training interaction cannot be imported')
        task = tasks[report['task_id']]
        proposal_path = source / 'proposals' / (stable_hash('factorial/' + str(report['iteration'])) + '.json')
        proposal = read(proposal_path)
        decision = proposal.get('active_selection') or report.get('active_search')
        if not decision or not decision.get('graphs'):
            raise ValueError('rebuild requires committed active factorial graphs')
        graphs = {k: decode_graph(v) for k, v in decision['graphs'].items()}
        def bind(row, expected_graph, check_only=False):
            sampled = deepcopy(task)
            sampled.metadata.update(generation_seed=row['seed'], evaluation_seed=row['seed'], replicate_label=row['seed'])
            expected_id = stable_hash([stable_hash(old_protocol), asdict(sampled), graph_payload(expected_graph), row['episode']])
            key = cache_key(task.task_id, expected_graph, row['seed'], row['episode'])
            previous = state.get('inherited_training_cache', {}).get(key)
            matches = row['task_id'] == task.task_id and (row['evaluation_id'] == expected_id or previous == record_paths[row['evaluation_id']])
            if check_only:
                return matches
            if not matches:
                raise ValueError('committed graph and saved observations disagree')
            value = record_paths[row['evaluation_id']]
            if key in aliases and aliases[key] != value:
                raise ValueError('ambiguous inherited graph payload')
            aliases[key] = value
        cells = {}
        for label, graph_value in graphs.items():
            ids = [r['evaluation_id'] for r in report['cells'].get(label, [])]
            rows = [records[i] for i in ids]
            for row in rows:
                bind(row, graph_value)
            cells[label] = rows
        parent = decode_graph(proposal['request']['parent'])
        before = [r for r in records.values() if bind(r, parent, check_only=True)]
        before.sort(key=lambda r: cfg['evaluation_seeds'].index(r['seed']))
        for row in before:
            bind(row, parent)
        packet = partial.experiment(task.task_id, cfg['evaluation_seeds'], before, cells)
        descriptors = decision.get('descriptors') or {k: factor_descriptor(task, graphs['anchor'], graphs[k], context_view(task, before)) for k in ('a', 'b')}
        dimensional.observe(graph, task, descriptors, packet, decision['strategies'], graphs, 'factorial/' + str(report['iteration']))
        reports.append({'iteration': report['iteration'], 'task_id': task.task_id,
                        'complete_cells': packet['complete_cells'], 'partial_cells': packet['partial_cells']})
    protocol = deepcopy(old_protocol)
    protocol.update(config=cfg, dimension_learning_protocol=dimensional.VERSION)
    # This is an explicit training import across learning code versions, not an
    # ordinary resume. Historical records keep their original identity/protocol.
    # Model, tools, verifier profiles, assets and all budget limits stay fixed.
    migration = {'source_code_hash': old_protocol['signature'].get('code_hash'),
                 'target_code_hash': code_fingerprint(),
                 'historical_observations': 'immutable_training_evidence_not_reassessed'}
    if 'code_hash' in protocol['signature']:
        protocol['signature']['code_hash'] = migration['target_code_hash']
    namespaces = state.get('inherited_node_namespaces', []) + [old_protocol['signature']]
    state['inherited_node_namespaces'] = list({stable_hash(ns): ns for ns in namespaces}.values())
    state.update(protocol_hash=stable_hash(protocol), learned=False, validated=False, admitted_ids=[],
                 signed_interaction_graph=graph.data, inherited_training_cache=aliases)
    state['learning_continuation'] = {'source': str(source), 'source_protocol_hash': stable_hash(old_protocol),
                                     'inherited_budget': deepcopy(ledger)}
    # Historical stopping decisions under the old learning policy cannot suppress new exploration.
    state['stopping'] = {}
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.learning-import-', dir=destination.parent) as tmp:
        stage = Path(tmp) / 'run'
        stage.mkdir()
        for path in paths:
            target = stage / path.relative_to(source)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
        # Cache contains paths to original immutable media; no bulk video copy needed.
        for folder in ('node_cache', 'graphs', 'interactions', 'partial_learning', 'proposals', 'search_decisions'):
            if (source / folder).exists():
                shutil.copytree(source / folder, stage / folder)
        for relative in ('verifier/auto_review_budget.json',):
            if (source / relative).exists():
                read(source / relative)
                target = stage / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source / relative, target)
        write_json(stage / 'protocol.json', protocol)
        write_json(stage / 'checkpoint.json', state)
        write_json(stage / 'signed_interaction_graph.json', graph.data)
        from evovideo_skill.conditioning_search import search_options
        write_json(stage / 'signed_interaction_summary.json', graph.view(search_options(config)))
        write_json(stage / 'exploration_strategy_memory.json', {
            'protocol': dimensional.VERSION, 'admission_eligible': False,
            'entries': graph.data.get('exploration_strategies', {})})
        # Detect concurrent source changes before publishing anything.
        for name, digest in sources.items():
            if hashlib.sha256((source / name).read_bytes()).hexdigest() != digest:
                raise ValueError('source changed during import')
        audit = {'protocol': dimensional.VERSION, 'source': str(source), 'output_dir': str(destination),
            'model_calls': 0, 'generation_calls': 0, 'imported_training_records': len(records),
            'exploration_strategy_count': len(graph.data.get('exploration_strategies', {})),
            'inherited_budget': ledger, 'next_iteration': state['interaction_cursor']['next_index'],
            'max_searches': cfg['max_searches'], 'experiments': reports, 'source_sha256': sources,
            'code_migration': migration,
            'qualification': 'Exploration evidence only. Original outcomes unchanged; no admission bypass. '
                'Spent generation and automatic review budgets are carried forward. Keep source media available.'}
        write_json(stage / 'learning_import.json', audit)
        output_config = deepcopy(config)
        # The old JSON can predate CLI/environment overrides. Reuse resolved
        # nonsecret runtime values, not the stale defaults from that JSON.
        output_config['runtime'] = {**config.get('runtime', {}),
                                    **old_protocol['signature'].get('runtime', {})}
        output_config['output_dir'] = str(destination)
        write_json(stage / 'continuation_config.json', output_config)
        if destination.exists():
            destination.rmdir()
        stage.rename(destination)
    return {k: v for k, v in audit.items() if k != 'source_sha256'}


def restore_import_model(root):
    """Explicit opt-in: restore only model choice, never sandbox/permissions."""
    import os
    root = Path(root)
    audit = json.loads((root / 'learning_import.json').read_text())
    protocol = json.loads((root / 'protocol.json').read_text())
    state = json.loads((root / 'checkpoint.json').read_text())
    if (audit.get('protocol') != dimensional.VERSION or
            state.get('protocol_hash') != stable_hash(protocol) or
            state.get('learning_continuation', {}).get('source') != audit.get('source')):
        raise ValueError('model restoration requires a matching audited learning import')
    codex = protocol['signature'].get('planner', {}).get('codex_exec')
    if not isinstance(codex, dict) or 'model' not in codex:
        raise ValueError('import has no saved Codex model selection')
    model = codex['model']
    if model is not None and (not isinstance(model, str) or not model.strip()):
        raise ValueError('invalid saved Codex model')
    if model is None:
        os.environ.pop('CODEX_TOOL_MODEL', None)
    else:
        os.environ['CODEX_TOOL_MODEL'] = model
    return model


def repair_import(root, dataset):
    """Repair an untouched pre-start import by reproducing it from its source.

    Reject any new learning state, changed source, media or imported observation.
    Does not reset a running experiment or waive normal signature checks.
    Caller holds destination and source locks.
    """
    root = Path(root).resolve()
    audit = json.loads((root / 'learning_import.json').read_text())
    source = Path(audit['source'])
    config = json.loads((root / 'continuation_config.json').read_text())
    protocol = json.loads((root / 'protocol.json').read_text())
    state = json.loads((root / 'checkpoint.json').read_text())
    if (audit.get('protocol') != dimensional.VERSION or
            state['protocol_hash'] != stable_hash(protocol)):
        raise ValueError('not a consistent dimension learning import')
    for name, digest in audit['source_sha256'].items():
        path = source / name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError('source changed since import: ' + name)
    with tempfile.TemporaryDirectory(prefix='.repair-learning-import-', dir=root.parent) as tmp:
        rebuilt = Path(tmp) / 'run'
        prepare(source, rebuilt, config, dataset)
        expected = json.loads((rebuilt / 'checkpoint.json').read_text())
        new_protocol = json.loads((rebuilt / 'protocol.json').read_text())
        # The predecessor importer did not record inherited cache namespaces.
        comparable = deepcopy(state)
        comparable.setdefault('inherited_node_namespaces', expected['inherited_node_namespaces'])
        if {k: v for k, v in comparable.items() if k != 'protocol_hash'} != {
                k: v for k, v in expected.items() if k != 'protocol_hash'}:
            raise ValueError('import has training progress or changed state; refusing to reset it')
        differences = changed_fields(protocol, new_protocol)
        if set(differences) - {'signature.code_hash'}:
            raise ValueError('repair may only migrate code identity: ' + ', '.join(differences))
        # Reject extra or modified observations and cache/planning state too.
        for folder in ('evaluations', 'unobserved_evaluations', 'node_cache', 'graphs',
                       'interactions', 'partial_learning', 'proposals', 'search_decisions'):
            def hashes(base):
                return {str(p.relative_to(base)): hashlib.sha256(p.read_bytes()).hexdigest()
                        for p in base.rglob('*') if p.is_file()}
            if hashes(root / folder) != hashes(rebuilt / folder):
                raise ValueError('import contents changed: ' + folder)
        budget_path = Path('verifier/auto_review_budget.json')
        def read_optional(path):
            return json.loads(path.read_text()) if path.exists() else None
        if read_optional(root / budget_path) != read_optional(rebuilt / budget_path):
            raise ValueError('automatic review budget changed after import')
        new_config = json.loads((rebuilt / 'continuation_config.json').read_text())
        new_config['output_dir'] = str(root)
        receipt = {'changed_fields': differences, 'model_calls': 0, 'generation_calls': 0,
                   'old_protocol_hash': stable_hash(protocol),
                   'new_protocol_hash': stable_hash(new_protocol),
                   'inherited_budget': state['ledger'],
                   'next_iteration': state['interaction_cursor']['next_index']}
        # Backups are immutable; only the imported destination is modified.
        backup = root / 'import_repair_backup'
        backup.mkdir(exist_ok=True)
        for name in ('protocol.json', 'checkpoint.json', 'continuation_config.json', 'learning_import.json'):
            if not (backup / name).exists():
                shutil.copy2(root / name, backup / name)
        audit['code_migration'] = json.loads((rebuilt / 'learning_import.json').read_text())['code_migration']
        audit['import_repair'] = receipt
        write_json(root / 'continuation_config.json', new_config)
        write_json(root / 'learning_import.json', audit)
        write_json(root / 'protocol.json', new_protocol)
        write_json(root / 'checkpoint.json', expected)
        write_json(root / 'import_repair.json', receipt)
    return receipt
