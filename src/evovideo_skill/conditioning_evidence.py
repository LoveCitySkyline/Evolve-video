"""Train-only empirical evidence for exploration, separate from strategy admission.

Unknown dimensions keep identification intervals. No posterior confidence claim,
no imputed reward, and no validation/test feedback. Task-balanced aggregation
prevents repeated adaptive draws on a task from creating independent support.
"""
from copy import deepcopy
import statistics

from evovideo_skill.research_subgraphs import stable_hash
from evovideo_skill.conditioning_memory import task_state, portable_recipe

VERSION = 'dimension-conditioned-learning-v1'


def compact(effect):
    def clean(value):
        if isinstance(value, dict):
            return {k: clean(v) for k, v in value.items() if k != 'pairs'}
        if isinstance(value, list):
            return [clean(v) for v in value]
        return value
    return clean(effect)


def summarize(observations):
    """Fixed task denominator per dimension; absent dimensions stay unknown."""
    rows, seen = [], set()
    for key, row in observations.items():
        ident = (row['task_id'], row.get('sample_id', key))
        if ident not in seen:
            rows.append(row)
            seen.add(ident)
    if not rows:
        return None
    tasks = sorted({r['task_id'] for r in rows})
    metrics = sorted({k for r in rows for k in r['effect']['metrics']})
    def dimension(name):
        lo, hi, points, known_tasks = [], [], [], []
        for task in tasks:
            group = [r['effect'] for r in rows if r['task_id'] == task]
            values = [e['quality'] if name == '$quality' else e['metrics'].get(name) for e in group]
            # Factorial interactions have range [-2, 2], marginals [-1, 1].
            limits = [2 if e.get('kind') == 'interaction' else 1 for e in group]
            lo.append(statistics.mean(v['lower'] if v else -bound for v, bound in zip(values, limits)))
            hi.append(statistics.mean(v['upper'] if v else bound for v, bound in zip(values, limits)))
            if all(v and v['complete'] for v in values):
                points.append(statistics.mean(v['mean'] for v in values))
                known_tasks.append(task)
        return {'mean': statistics.mean(points) if len(points) == len(tasks) else None,
                'lower': statistics.mean(lo), 'upper': statistics.mean(hi),
                'measured_tasks': known_tasks, 'task_support': len(tasks),
                'measured_seed_pairs': sum((r['effect']['quality'] if name == '$quality' else
                    r['effect']['metrics'].get(name, {})).get('measured_count', 0) for r in rows),
                'planned_seed_pairs': sum(r['effect']['quality']['planned_count'] for r in rows)}
    costs = [r['effect']['cost'].get('means') for r in rows]
    fields = ('calls', 'generated_seconds', 'normalized_calls', 'normalized_seconds',
              'net_gain_lower', 'net_gain_upper')
    cost = {k: statistics.mean(statistics.mean(r['effect']['cost']['means'][k]
            for r in rows if r['task_id'] == task) for task in tasks) for k in fields} if all(costs) else None
    dimensions = {k: dimension(k) for k in metrics}
    return {'quality': dimension('$quality'), 'metrics': dimensions, 'cost': cost,
            'task_support': len(tasks), 'experiment_count': len(rows),
            'measured_metric_gains': {k: v['mean'] for k, v in dimensions.items() if v['mean'] is not None},
            'regressions': {k: v['upper'] for k, v in dimensions.items() if v['upper'] < 0},
            'selection_eligible': False,
            'qualification': 'Task-balanced empirical bounds for exploration, not confidence intervals or admission.'}


def observe(graph, task, descriptors, packet, strategies, graphs, event_id):
    if not event_id.startswith('factorial/') or packet['task_id'] != task.task_id:
        raise ValueError('dimension evidence requires a matching training factorial')
    def put(entry, effect, kind):
        sample_id = stable_hash([task.task_id, kind, effect['quality'].get('pairs', []),
                                 effect['metrics'], effect['cost']])
        effect = compact(effect)
        effect['kind'] = kind
        # Replaying a durable iteration replaces its partial snapshot, not another draw.
        entry.setdefault('bounded_observations', {})[event_id] = {
            'task_id': task.task_id, 'effect': effect, 'sample_id': sample_id}
    for label in ('a', 'b'):
        if label not in packet['comparisons_to_anchor']:
            continue
        d = descriptors[label]
        node = graph.data['nodes'].setdefault(d['factor_id'], {**deepcopy(d), 'observations': {}})
        node['evidence_key'] = descriptor_key(d)
        put(node, packet['comparisons_to_anchor'][label], 'marginal')
    keys = sorted(descriptors[k]['factor_id'] for k in ('a', 'b'))
    if packet.get('interaction'):
        edge = graph.data['edges'].setdefault(stable_hash(keys)[:24], {'factors': keys,
            'transfer_factors': sorted(d.get('transfer_id', d['factor_id']) for d in descriptors.values()),
            'observations': {}})
        edge['evidence_key'] = stable_hash(sorted(descriptor_key(d) for d in descriptors.values()))
        put(edge, packet['interaction'], 'interaction')
    # Direct joint estimates are preferable to adding correlated marginal/interaction bounds.
    if 'joint' in packet['comparisons_to_anchor']:
        entry = graph.data.setdefault('joint_evidence', {}).setdefault(stable_hash(keys)[:24], {
            'factors': keys, 'transfer_factors': sorted(d.get('transfer_id', d['factor_id']) for d in descriptors.values())})
        entry['evidence_key'] = stable_hash(sorted(descriptor_key(d) for d in descriptors.values()))
        put(entry, packet['comparisons_to_anchor']['joint'], 'marginal')
    for label, strategy in strategies.items():
        if label not in packet['comparisons_to_anchor']:
            continue
        descriptor = descriptors.get(label)
        key = descriptor['factor_id'] if descriptor else stable_hash(['joint', keys])[:24]
        entry = graph.data.setdefault('exploration_strategies', {}).setdefault(key, {
            'strategy_id': key, 'strategy': deepcopy(strategy),
            'scope': {k: task_state(task)[k] for k in ('family', 'mode', 'requires_audio')},
            'recipe': portable_recipe(graphs[label]), 'admitted': False})
        put(entry, packet['comparisons_to_anchor'][label], 'marginal')
    graph.data['learning_protocol'] = VERSION


def descriptor_key(descriptor):
    context = {k: v for k, v in descriptor['context'].items() if k not in {'criteria', 'failed_criteria'}}
    return stable_hash([context, descriptor['before'], descriptor['after']])


def lookup(table, key, transfer, options, evidence_key=None):
    entry = table.get(key, {})
    exact_rows = dict(entry.get('bounded_observations', {}))
    if evidence_key is not None:
        for ident, value in table.items():
            if ident != key and value.get('evidence_key') == evidence_key:
                exact_rows.update({ident + '/' + k: v for k, v in value.get('bounded_observations', {}).items()})
    exact = summarize(exact_rows)
    if exact:
        return {**exact, 'source': 'exact'}
    rows = {}
    if options['structural_backoff']:
        for ident, value in table.items():
            if transfer(value):
                rows.update({ident + '/' + k: v for k, v in value.get('bounded_observations', {}).items()})
    pooled = summarize(rows)
    if pooled and pooled['task_support'] >= options['backoff_min_tasks']:
        return {**pooled, 'source': 'structural_backoff'}
    return None


def predict(graph, descriptors, options):
    keys = sorted(d['factor_id'] for d in descriptors)
    transfer_keys = sorted(d.get('transfer_id', d['factor_id']) for d in descriptors)
    joint = lookup(graph.data.get('joint_evidence', {}), stable_hash(keys)[:24],
                   lambda e: e.get('transfer_factors') == transfer_keys, options,
                   stable_hash(sorted(descriptor_key(d) for d in descriptors)))
    if joint:
        return {**joint, 'basis': 'direct_joint'}
    parts = [lookup(graph.data['nodes'], d['factor_id'],
                    lambda e, d=d: e.get('transfer_id') == d.get('transfer_id') and d.get('transfer_id') is not None,
                    options, descriptor_key(d)) for d in descriptors]
    parts.append(lookup(graph.data['edges'], stable_hash(keys)[:24],
                       lambda e: e.get('transfer_factors') == transfer_keys, options,
                       stable_hash(sorted(descriptor_key(d) for d in descriptors))))
    if not any(parts):
        return None
    metrics = sorted({k for p in parts if p for k in p['metrics']})
    def combine(name):
        lows, highs, points = [], [], []
        for index, part in enumerate(parts):
            value = (part['quality'] if name == '$quality' else part['metrics'].get(name)) if part else None
            bound = 2 if index == 2 else 1
            lows.append(value['lower'] if value else -bound)
            highs.append(value['upper'] if value else bound)
            points.append(value['mean'] if value else None)
        # Joint minus anchor is a normalized marginal, hence [-1,1].
        lower, upper = max(-1., sum(lows)), min(1., sum(highs))
        if lower > upper:  # inconsistent transferred estimates are not a confident prediction
            lower, upper = -1., 1.
        point = sum(points) if all(v is not None for v in points) else None
        return {'lower': lower, 'upper': upper,
                'mean': point if point is not None and lower <= point <= upper else None}
    return {'quality': combine('$quality'), 'metrics': {k: combine(k) for k in metrics},
            'source': 'factor_and_interaction_bounds', 'basis': 'factorial_sum',
            'parts': parts, 'selection_eligible': False}


def acquisition(prediction, config):
    """A scheduling index, explicitly not a quality estimate or a missing reward.

    Prefer the configured axes, never both axes and their children. The worst
    established regression remains a risk term even outside those axes.
    """
    from evovideo_skill.conditioning_bargaining import options
    o = options(config)
    names = o['metrics'] or sorted(k for k in prediction['metrics'] if k.startswith('axis.'))
    raw_fallback = not names and bool(prediction['metrics'])
    if raw_fallback:
        names = sorted(prediction['metrics'])
    values = [prediction['metrics'].get(k, {'lower': -1., 'upper': 1., 'mean': None}) for k in names]
    if not values:
        values = [prediction['quality']]
    # Generic tasks without declared axes use the worst dimension, not an
    # average that would give duplicated aggregate/child criteria extra votes.
    combine = min if raw_fallback else statistics.mean
    lower = combine(v['lower'] for v in values)
    upper = combine(v['upper'] for v in values)
    beta = min(1., config.get('active_graph_search', {}).get('exploration_beta', .5))
    regressions = {k: v['upper'] for k, v in prediction['metrics'].items() if v['upper'] < 0}
    risk = min([0., *regressions.values()])
    return {'index': lower + beta * (upper - lower) + risk,
            'lower': lower, 'upper': upper, 'dimensions': names or ['$quality'],
            'aggregation': 'worst_dimension' if raw_fallback else 'configured_dimensions_or_axes',
            'regression_risk': risk, 'regressions': regressions,
            'qualification': 'Bound interpolation plus worst established regression for scheduling only; '
                'unknown is an interval, not a measured zero. No admission or utility claim.'}


def retrieve(graph, task, limit):
    state = task_state(task)
    rows = []
    for entry in graph.data.get('exploration_strategies', {}).values():
        if all(state[k] == v for k, v in entry['scope'].items()):
            row = {k: deepcopy(v) for k, v in entry.items() if k != 'bounded_observations'}
            row['evidence'] = summarize(entry['bounded_observations'])
            rows.append(row)
    # Preserve negative experiences as warnings; do not retrieve only successes.
    return sorted(rows, key=lambda r: r['strategy_id'])[:limit]
