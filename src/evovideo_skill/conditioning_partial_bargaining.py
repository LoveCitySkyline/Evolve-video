"""Identification bounds for training under the existing bargaining objective.

No imputed reward, VLM call, admission decision or budget mutation. Validated
axis aggregation is extended monotonically to boxes; complete evidence retains
the original singleton KS/Nash signal, including its discontinuous tie tier.
"""
from copy import deepcopy
import math
import statistics

from evovideo_skill import conditioning_bargaining as bargaining

VERSION = 'bounded-axis-training-v1'
COST_FIELDS = ('calls', 'generated_seconds', 'normalized_calls', 'normalized_seconds')


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def interval(lo, hi):
    if not finite(lo) or not finite(hi) or lo > hi + 1e-12:
        raise ValueError('invalid finite identification interval')
    return [float(lo), float(max(lo, hi))]


def blocked(record):
    meta = record.get('verification', {})
    return (set(meta.get('unobserved_criteria', [])) |
            set(meta.get('disagreement_criteria', [])) |
            set(meta.get('scope_issues', {})) |
            {k for k, v in meta.get('criterion_processing_states', {}).items()
             if v != 'measured'})


def measured_scores(record):
    unavailable = blocked(record)
    return {k: float(v) for k, v in record.get('criterion_scores', {}).items()
            if k not in unavailable and finite(v) and 0 <= v <= 1}


def aggregate_axis(axis, spec, leaves):
    components = spec.get('components')
    if (not isinstance(components, dict) or not components or
            any(not isinstance(ns, list) or not ns or len(ns) != len(set(ns))
                for ns in components.values())):
        raise ValueError('missing/invalid declared axis components: ' + axis)
    members = {n for ns in components.values() for n in ns}
    if members != set(spec.get('members', [])) or not members <= leaves.keys():
        raise ValueError('axis membership differs from declared components: ' + axis)
    kind = spec.get('aggregation')
    def endpoint(i):
        if kind == 'mean_of_event_conjunctions':
            return statistics.mean(min(leaves[n][i] for n in ns) for ns in components.values())
        values = {k: statistics.mean(leaves[n][i] for n in ns) for k, ns in components.items()}
        if kind == 'equal_shot_then_phase_then_criterion_mean':
            shots = {}
            for k, v in values.items():
                if ':' not in k:
                    raise ValueError('state component lacks shot/phase key')
                shots.setdefault(k.split(':')[0], []).append(v)
            return statistics.mean(statistics.mean(v) for v in shots.values())
        if kind == 'minimum_of_component_means':
            return min(values.values())
        raise ValueError('unsupported axis aggregation: ' + str(kind))
    return interval(endpoint(0), endpoint(1))


def axis_bounds(record):
    packet = record.get('quality_axes', {})
    if packet.get('protocol') != 'story-quality-axes-v1' or not packet.get('axes'):
        raise ValueError('matching declared quality axes required')
    scores, unavailable, result = measured_scores(record), blocked(record), {}
    for axis, spec in packet['axes'].items():
        members = spec.get('members', [])
        leaves = {n: [scores[n], scores[n]] if n in scores else [0., 1.] for n in members}
        bounds = aggregate_axis(axis, spec, leaves)
        missing = sorted(n for n in members if n not in scores)
        cached = spec.get('score')
        # Some generic scores are stored only in the validated axis packet.
        # A stale numeric axis can never override explicit unresolved members.
        valid_cached = (spec.get('status') == 'measured' and not spec.get('missing')
                        and not unavailable.intersection(members) and finite(cached) and 0 <= cached <= 1)
        if valid_cached:
            if not missing and any(abs(x - cached) > 1e-9 for x in bounds):
                raise ValueError('cached axis disagrees with source aggregation: ' + axis)
            bounds = [float(cached), float(cached)]
        result[axis] = {'bounds': bounds, 'unknown_members': missing,
                        'source_components': deepcopy(spec['components']),
                        'aggregation': spec['aggregation'],
                        'cached_measured_axis_used': bool(valid_cached)}
    return result


def exact_cost(record, search_cost=None):
    cost = deepcopy(record.get('generation_cost', {}))
    if any(not finite(cost.get(k)) or cost[k] < 0 for k in COST_FIELDS):
        raise ValueError('exact observed generation cost required; missing is not zero')
    if search_cost is not None:
        for k in ('search_calls', 'search_seconds'):
            if not finite(search_cost.get(k)) or search_cost[k] < 0:
                raise ValueError('invalid saved cold search cost')
        for k in ('baseline_calls', 'baseline_generated_seconds'):
            if not finite(cost.get(k)) or cost[k] <= 0:
                raise ValueError('positive cost normalization baseline required')
        cost.update(calls=search_cost['search_calls'], generated_seconds=search_cost['search_seconds'],
                    normalized_calls=search_cost['search_calls'] / cost['baseline_calls'],
                    normalized_seconds=search_cost['search_seconds'] / cost['baseline_generated_seconds'])
    return cost


def profile_bounds(axes, cost, objective):
    ends = [bargaining.from_values({k: v['bounds'][i] for k, v in axes.items()}, cost, objective)
            for i in (0, 1)]
    return {'score': interval(ends[0]['score'], ends[1]['score']),
            'nash_log': interval(ends[0]['nash_log'], ends[1]['nash_log']),
            'cost_attainment': ends[0]['attainment']['cost'],
            'feasibility': 'guaranteed' if ends[0]['feasible'] else
                           'impossible' if not ends[1]['feasible'] else 'unresolved',
            'possible_bottlenecks_at_endpoints': sorted(set(ends[0]['bottlenecks'] + ends[1]['bottlenecks']))}


def difference(a, b):
    return interval(b[0] - a[1], b[1] - a[0])


def selection_bounds(primary, secondary, objective):
    """Enclose both tiers whenever a KS tie is possible, never mix their means."""
    if objective['method'] != 'ks' or not objective['ks_tiebreak']:
        return primary, 'primary'
    tie = [math.tanh(x) for x in secondary]
    eps = 1e-12  # Same singleton tie tolerance as conditioning_bargaining.annotate.
    if primary[0] >= -eps and primary[1] <= eps:
        return tie, 'guaranteed_primary_tie'
    if primary[0] <= eps and primary[1] >= -eps:
        return interval(min(primary[0], tie[0]), max(primary[1], tie[1])), 'possible_primary_or_tie'
    return primary, 'primary'


def pair_signal(before, after, config, after_search_cost=None):
    """Pure train signal. Full-evidence admission continues to be checked elsewhere."""
    if (before.get('task_id'), before.get('seed')) != (after.get('task_id'), after.get('seed')):
        raise ValueError('unpaired task/seed')
    if not before.get('task_id') or before.get('seed') is None:
        raise ValueError('missing pair identity')
    for field in ('verifier_protocol', 'shared_observation_protocol', 'profile'):
        if before.get('verification', {}).get(field) != after.get('verification', {}).get(field):
            raise ValueError('measurement contract changed: ' + field)
    objective = bargaining.options(config)
    if not objective['enabled'] or objective['metric_source'] != 'axes':
        raise ValueError('bounded axis learner requires the frozen enabled axes objective')
    for row in (before, after):
        if row.get('bargaining_objective', objective) != objective:
            raise ValueError('saved bargaining objective differs from frozen config')
    aa, bb = axis_bounds(before), axis_bounds(after)
    if aa.keys() != bb.keys():
        raise ValueError('paired axis dimensions changed')
    for k in aa:
        if any(aa[k][f] != bb[k][f] for f in ('source_components', 'aggregation')):
            raise ValueError('paired axis definitions changed: ' + k)
    names = objective['metrics'] or sorted(aa)
    if not names or any(k not in aa for k in names):
        raise ValueError('missing configured objective axis')
    aa, bb = {k: aa[k] for k in names}, {k: bb[k] for k in names}
    ac, bc = exact_cost(before), exact_cost(after, after_search_cost)
    for k in ('objective', 'baseline_calls', 'baseline_generated_seconds'):
        if ac.get(k) != bc.get(k):
            raise ValueError('paired cost contract changed: ' + k)
    ap, bp = profile_bounds(aa, ac, objective), profile_bounds(bb, bc, objective)
    primary, secondary = difference(ap['score'], bp['score']), difference(ap['nash_log'], bp['nash_log'])
    signal, tier = selection_bounds(primary, secondary, objective)
    av, bv = measured_scores(before), measured_scores(after)
    return {'protocol': VERSION, 'task_id': before['task_id'], 'seed': before['seed'],
            'selection_signal_bounds': signal, 'selection_tier': tier,
            'primary_gain_bounds': primary, 'nash_log_gain_bounds': secondary,
            'axis_gain_bounds': {k: difference(aa[k]['bounds'], bb[k]['bounds']) for k in aa},
            'measured_metric_deltas': {k: bv[k] - av[k] for k in sorted(av.keys() & bv.keys())},
            'before_axes': aa, 'after_axes': bb, 'before_profile': ap, 'after_profile': bp,
            'cold_cost': {'before': {k: ac[k] for k in COST_FIELDS},
                          'after': {k: bc[k] for k in COST_FIELDS},
                          'delta': {k: bc[k] - ac[k] for k in COST_FIELDS}},
            'selection_eligible': False,
            'qualification': 'Identification bounds on validated measurements, not confidence intervals or visual truth. '
                'Unknown leaves remain unknown even if parent algebra is determined. Training only; '
                'original complete-evidence admission, metric protections and budgets are unchanged.'}
