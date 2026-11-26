"""Partial training evidence, never a complete reward or a strategy admission.

Every estimate retains the declared seed denominator. Unknown normalized quality
has range [0, 1], NOT score zero. Only complete dimensions have point estimates.
These are identification bounds on saved measurements, not confidence intervals
and not a correction for verifier bias.
"""
from copy import deepcopy
import math
import statistics

from evovideo_skill.conditioning_memory import metric_vector
from evovideo_skill.conditioning_cost import cost_options
from evovideo_skill.quality_axes import from_evaluation

VERSION = "partial-conditioning-evidence-v1"


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def complete(records, seeds):
    return (bool(seeds) and len(set(seeds)) == len(seeds) and len(records) == len(seeds)
            and [r.get('seed') for r in records] == list(seeds)
            and all(r.get('status') == 'ok' and finite(r.get('score')) and 0 <= r['score'] <= 1 for r in records))


def partial_record(details, rules=None):
    """Build planner-safe evidence from a saved abstention, without its reward.

    Never use the rollout's scalar/metric fallback values for an incomplete
    evaluation. Processing states override numeric leftovers in provider data.
    """
    evaluation = deepcopy(details.get('evaluation', {}))
    meta = evaluation.get('verification_metadata', details.get('verification', {}))
    blocked = set(meta.get('unobserved_criteria', [])) | set(meta.get('disagreement_criteria', []))
    blocked.update(k for k, state in meta.get('criterion_processing_states', {}).items() if state != 'measured')
    blocked.update(meta.get('scope_issues', {}))
    scores = {k: float(v) for k, v in evaluation.get('criterion_scores', {}).items()
              if k not in blocked and finite(v) and 0 <= v <= 1}
    evaluation['criterion_scores'] = {**scores, **{k: None for k in blocked}}
    evaluation['verification_metadata'] = deepcopy(meta)
    result = {k: deepcopy(details[k]) for k in (
        'evaluation_id', 'task_id', 'seed', 'graph_id', 'episode', 'video',
        'generation_cost', 'reserved_budget_delta', 'process_diagnostics', 'wall_seconds',
        'acceptance', 'project_state_path', 'video_files') if k in details}
    result.update(status='evidence_incomplete', score=None, partial_protocol=VERSION,
                  criterion_scores=scores, verification=deepcopy(meta),
                  quality_axes=from_evaluation(evaluation, rules or {}),
                  feedback={'measurement_status': 'partial', 'metrics': {
                      k: {'score': v} for k, v in scores.items()},
                      'unresolved_criteria': sorted(blocked), 'failed_segments': [],
                      'qualification': 'Measured siblings only; no complete reward. Unknown is not a defect.'})
    result['unknown_dimensions'] = sorted(blocked | {
        k for k, row in result['quality_axes']['axes'].items() if row['score'] is None})
    return result


def _index(records, seeds):
    result = {}
    for row in records:
        seed = row['seed']
        if seed not in seeds or seed in result:
            raise ValueError('duplicate or unplanned seed in partial evidence')
        result[seed] = row
    return result


def _summary(rows):
    known = [r['value'] for r in rows if r['value'] is not None]
    done = len(known) == len(rows)
    return {'mean': statistics.mean(known) if done else None,
            'lower': statistics.mean(r['lower'] for r in rows),
            'upper': statistics.mean(r['upper'] for r in rows),
            'measured_seeds': [r['seed'] for r in rows if r['value'] is not None],
            'unresolved_seeds': [r['seed'] for r in rows if r['value'] is None],
            'planned_count': len(rows), 'measured_count': len(known),
            'complete': done, 'pairs': rows}


def _value(record, name):
    if record is None:
        return None
    if name == '$quality':
        value = record.get('score') if record.get('status') == 'ok' else None
    else:
        value = metric_vector(record).get(name)
    return float(value) if finite(value) and 0 <= value <= 1 else None


def contrast(cells, coefficients, seeds):
    """Paired marginal or factorial bounds, including absent arms/replicates."""
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError('partial evidence requires unique planned seeds')
    indexed = {k: _index(cells.get(k, []), seeds) for k in coefficients}
    records = [r for group in indexed.values() for r in group.values()]
    if len({r['task_id'] for r in records}) > 1:
        raise ValueError('partial contrast crosses tasks')
    # Even partial measurements must share the original measurement contract.
    for field in ('verifier_protocol', 'shared_observation_protocol', 'profile'):
        values = [r.get('verification', {}).get(field) for r in records]
        if values and any(v != values[0] for v in values):
            raise ValueError('partial contrast measurement contract changed: ' + field)
    dimensions = sorted({k for r in records for k in metric_vector(r)} |
                        {k for r in records for k in r.get('unknown_dimensions', [])} |
                        {k for r in records for k in r.get('verification', {}).get('unobserved_criteria', [])} |
                        {k for r in records for k in r.get('verification', {}).get('disagreement_criteria', [])})
    def measure(name):
        rows = []
        for seed in seeds:
            values = {k: _value(indexed[k].get(seed), name) for k in coefficients}
            lower = upper = 0.
            for k, coefficient in coefficients.items():
                value = values[k]
                lo, hi = (0., 1.) if value is None else (value, value)
                lower += coefficient * (lo if coefficient > 0 else hi)
                upper += coefficient * (hi if coefficient > 0 else lo)
            rows.append({'seed': seed, 'value': lower if all(v is not None for v in values.values()) else None,
                         'lower': lower, 'upper': upper, 'values': values,
                         'evaluation_ids': {k: indexed[k].get(seed, {}).get('evaluation_id') for k in coefficients}})
        return _summary(rows)
    quality = measure('$quality')
    dimensions = {name: measure(name) for name in dimensions}
    cost_rows = []
    for seed in seeds:
        costs = {k: indexed[k].get(seed, {}).get('generation_cost') for k in coefficients}
        available = all(c and all(finite(c.get(f)) and c[f] >= 0 for f in
                        ('calls', 'generated_seconds', 'normalized_calls', 'normalized_seconds')) for c in costs.values())
        if not available:
            cost_rows.append({'seed': seed, 'observed': False})
            continue
        reference = next(iter(costs.values()))
        if any(any(c.get(f) != reference.get(f) for f in
                   ('objective', 'baseline_calls', 'baseline_generated_seconds')) for c in costs.values()):
            raise ValueError('partial contrast cost contract changed')
        row = {'seed': seed, 'observed': True, **{f: sum(coefficients[k] * c[f] for k, c in costs.items())
               for f in ('calls', 'generated_seconds', 'normalized_calls', 'normalized_seconds')}}
        if not isinstance(reference.get('objective'), dict) or not {'call_weight', 'second_weight'} <= reference['objective'].keys():
            raise ValueError('partial net bounds require the saved cost weights')
        objective = cost_options({'cost_objective': reference['objective']})
        penalty = (objective['call_weight'] * row['normalized_calls'] +
                   objective['second_weight'] * row['normalized_seconds'])
        q = quality['pairs'][len(cost_rows)]
        row.update(net_gain=q['value'] - penalty if q['value'] is not None else None,
                   net_gain_lower=q['lower'] - penalty, net_gain_upper=q['upper'] - penalty)
        cost_rows.append(row)
    all_cost = all(r['observed'] for r in cost_rows)
    return {'protocol': VERSION, 'quality': quality, 'metrics': dimensions,
            'complete_metric_deltas': {k: v['mean'] for k, v in dimensions.items() if v['complete']},
            'cost': {'complete': all_cost, 'pairs': cost_rows,
                'means': {k: statistics.mean(r[k] for r in cost_rows) for k in
                          ('calls', 'generated_seconds', 'normalized_calls', 'normalized_seconds',
                           'net_gain_lower', 'net_gain_upper')} if all_cost else None,
                'basis': 'cold_graph_cost_not_cache_discounted'},
            'selection_eligible': False,
            'qualification': 'Full planned-seed bounds, not imputed scores or confidence intervals. '
                'Partial evidence guides exploration only; unchanged complete-evidence safeguards govern selection.'}


def experiment(task_id, seeds, parent, cells):
    paired = {k: contrast({'parent': parent, k: rows}, {'parent': -1, k: 1}, seeds)
              for k, rows in cells.items()}
    anchor = {k: contrast({'anchor': cells.get('anchor', []), k: rows}, {'anchor': -1, k: 1}, seeds)
              for k, rows in cells.items() if k != 'anchor'}
    interaction = contrast(cells, {'joint': 1, 'a': -1, 'b': -1, 'anchor': 1}, seeds) if 'joint' in cells else None
    return {'protocol': VERSION, 'task_id': task_id, 'planned_seeds': list(seeds),
            'comparisons_to_parent': paired, 'comparisons_to_anchor': anchor,
            'interaction': interaction,
            'complete_cells': [k for k, rows in cells.items() if complete(rows, seeds)],
            'partial_cells': [k for k, rows in cells.items() if not complete(rows, seeds)]}
