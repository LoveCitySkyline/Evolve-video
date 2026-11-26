"""Recover masked training signals from saved runs; no model or generation calls.

Writes only a new report when --output is provided. Does not change scores,
checkpoints, frozen strategies, selection/admission, or the original budget.
"""
import argparse
import hashlib
import json
from pathlib import Path

from evovideo_skill import conditioning_partial as partial
from evovideo_skill.conditioning_memory import paired_effect
from evovideo_skill.research_protocol import decode_graph


def recover(root):
    root = Path(root).resolve()
    if not (root / 'protocol.json').is_file():
        raise ValueError('run must contain protocol.json')
    sources = {}

    def read(path):
        data = path.read_bytes()
        sources[str(path.relative_to(root))] = hashlib.sha256(data).hexdigest()
        return json.loads(data)

    protocol = read(root / 'protocol.json')
    seeds = protocol['config']['evaluation_seeds']
    records = {}
    for folder in ('evaluations', 'unobserved_evaluations'):
        for path in sorted((root / folder).glob('*.json')):
            row = read(path)
            if (row.get('status') not in ('ok', 'evidence_incomplete') or
                    row.get('episode') != 'train/' + str(row.get('task_id'))):
                continue
            ident = row['evaluation_id']
            if ident in records or path.stem != ident:
                raise ValueError('ambiguous saved evaluation identity: ' + ident)
            records[ident] = partial.partial_record(row) if row['status'] == 'evidence_incomplete' else row
    proposals = {}
    for path in sorted((root / 'proposals').glob('*.json')):
        row = read(path)
        if row.get('operation', '').startswith('factorial/'):
            key = int(row['operation'].split('/')[-1])
            if key in proposals:
                raise ValueError('ambiguous factorial proposal')
            proposals[key] = row

    results = []
    for path in sorted((root / 'interactions').glob('*.json')):
        report = read(path)
        index, task = report['iteration'], report['task_id']
        proposal = proposals.get(index, {})
        graphs = proposal.get('active_selection', {}).get('graphs', {})
        # Committed active selections are authoritative. Do not reconstruct an
        # uncommitted planner answer or choose an arm based on its score.
        labels = list(dict.fromkeys([*graphs, *report.get('cells', {})]))
        if report.get('failed_cell') and report['failed_cell'] not in labels:
            labels.append(report['failed_cell'])
        eligible = [r for r in records.values() if r['task_id'] == task]

        def collect(graph_id, ids=()):
            rows = [r for r in eligible if r['evaluation_id'] in ids or
                    (graph_id is not None and r.get('graph_id') == graph_id)]
            by_seed = {}
            for row in rows:
                if row['seed'] not in seeds or row['seed'] in by_seed:
                    raise ValueError('duplicate/unplanned saved graph seed; cannot choose a survivor')
                by_seed[row['seed']] = row
            return [by_seed[s] for s in seeds if s in by_seed]

        try:
            before = collect(report['parent_graph'])
            cells = {}
            for label in labels:
                ids = {r['evaluation_id'] for r in report.get('cells', {}).get(label, [])}
                unknown = report.get('unknown_evaluation', {})
                if label == report.get('failed_cell') and unknown.get('evaluation_id'):
                    ids.add(unknown['evaluation_id'])
                gid = decode_graph(graphs[label]).graph_id if label in graphs else None
                if gid is None:
                    known_ids = {records[i]['graph_id'] for i in ids if i in records}
                    if len(known_ids) == 1:
                        gid = next(iter(known_ids))
                if gid is None and label == 'anchor' and not proposal:
                    gid = report['parent_graph']
                cells[label] = collect(gid, ids)
            packet = partial.experiment(task, seeds, before, cells)
            point_effects = {}
            if partial.complete(cells.get('anchor', []), seeds):
                for label in ('a', 'b', 'joint'):
                    if partial.complete(cells.get(label, []), seeds):
                        point_effects[label] = paired_effect(cells['anchor'], cells[label])
            packet.update(iteration=index, original_status=report.get('status'),
                          recovered_complete_pair_effects=point_effects,
                          saved_evaluation_ids=sorted({r['evaluation_id'] for rows in [before, *cells.values()] for r in rows}))
            results.append(packet)
        except (ValueError, KeyError, TypeError) as exc:
            results.append({'iteration': index, 'task_id': task, 'status': 'invalid_saved_evidence', 'error': str(exc)})
    return {'purpose': 'offline_partial_training_recovery_not_visual_validation_or_strategy_admission',
            'protocol': partial.VERSION, 'source_run': str(root), 'model_calls': 0, 'generation_calls': 0,
            'original_budget': read(root / 'checkpoint.json').get('ledger') if (root / 'checkpoint.json').exists() else None,
            'experiments': results, 'source_sha256': sources,
            'qualification': 'Saved observations only. Missing seeds/arms stay missing. Bounds are not confidence '
                'intervals. No survivor-only mean, no new visual evidence, no old score or budget changes.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, help='New JSON report; refuses to overwrite an existing file')
    args = parser.parse_args()
    result = recover(args.run_dir)
    if args.output:
        with args.output.open('x', encoding='utf-8') as handle:
            json.dump(result, handle, ensure_ascii=False, indent=2)
        print(json.dumps({'report': str(args.output), 'model_calls': 0, 'generation_calls': 0,
            'experiments': [{'iteration': r['iteration'], 'task_id': r['task_id'],
                'complete_cells': r.get('complete_cells'), 'partial_cells': r.get('partial_cells'),
                'recovered_complete_pairs': list(r.get('recovered_complete_pair_effects', {})),
                'partial_comparisons': {label: {
                    'quality_gain': e['quality']['mean'],
                    'quality_gain_bounds': [e['quality']['lower'], e['quality']['upper']],
                    'measured_seeds': e['quality']['measured_seeds'],
                    'unresolved_seeds': e['quality']['unresolved_seeds'],
                    'complete_metric_deltas': e['complete_metric_deltas'],
                    'cold_cost_delta': e['cost']['means']}
                    for label, e in r.get('comparisons_to_anchor', {}).items()},
                'error': r.get('error')} for r in result['experiments']]}, ensure_ascii=False, indent=2))
    else:
        print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
