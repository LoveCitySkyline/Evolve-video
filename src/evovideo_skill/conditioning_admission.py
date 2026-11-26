"""Evidence-aware relative selection, separate from exact task compliance.

This version is opt-in. It does not rewrite a measurement, call a model, spend a
budget, or mutate an existing experiment. Freeze its manifest before validation.
"""
from copy import deepcopy
import math
import re
import statistics

from evovideo_skill import conditioning_partial_bargaining as bounded
from evovideo_skill import conditioning_bargaining as bargaining
from evovideo_skill.conditioning_cost import cost_options, penalty
from evovideo_skill.research_subgraphs import stable_hash

VERSION = 'evidence-aware-admission-v1'
CORE_DROP = .5


def manifest(config):
    """Fixed, case-independent policy; reuse existing cost/effect thresholds."""
    b, c = bargaining.options(config), cost_options(config)
    if not b['enabled'] or b['metric_source'] != 'axes':
        raise ValueError('evidence-aware admission requires the declared axis bargaining objective')
    tolerance = config.get('max_metric_regression', .05)
    if not bounded.finite(tolerance) or not 0 <= tolerance <= 1:
        raise ValueError('invalid axis regression tolerance')
    result = {'version': VERSION, 'bargaining': b, 'cost_objective': c,
        'axis_regression_tolerance': tolerance, 'core_regression_threshold': CORE_DROP,
        'core_roles': ['source_event', 'last_declared_postcondition', 'source_invariant'],
        'auxiliary_roles': ['precondition', 'intermediate_postcondition'],
        'quality_aggregation': 'equal_declared_axes',
        'unknown_policy': 'identification_intervals_no_imputation',
        'strict_compliance_policy': 'report_original_unchanged',
        'selection_rule': 'robust_bargaining_gain_without_material_axis_or_core_loss',
        'duplicate_policy': 'no_parent_and_child_veto; matching_scoped_inputs_only',
        'min_positive_seed_fraction': config.get('min_positive_seed_fraction', 2 / 3),
        'gain_se_multiplier': config.get('gain_se_multiplier', 1.),
        'min_validation_tasks': config.get('min_validation_tasks', 1)}
    result['fingerprint'] = stable_hash(result)
    return result


def contracts(record):
    meta = record.get('verification', {})
    rules = meta.get('effective_criterion_contracts') or meta.get('criterion_contracts')
    if not isinstance(rules, dict) or not rules:
        raise ValueError('declared source criteria required; cannot infer missing task goals')
    return rules


def roles(rules):
    """Structural source roles, never inferred from scores or model prose.

    Each property's last declared postcondition is protected. An obligation is
    already represented by its source event, so it gets no additional veto.
    Intermediate boundaries remain measured and contribute to state quality.
    """
    last = {}
    for name in rules:
        m = re.fullmatch(r'story\.s(\d+)\.post\.(.+)', name)
        if m:
            last[m[2]] = max(int(m[1]), last.get(m[2], -1))
    out = {}
    for name in rules:
        m = re.fullmatch(r'story\.s(\d+)\.(pre|post|invariant|event|obligation)\.(.+)', name)
        if not m:
            out[name] = 'axis_member_or_diagnostic'
        elif m[2] == 'event':
            out[name] = 'source_event'
        elif m[2] == 'invariant':
            out[name] = 'source_invariant'
        elif m[2] == 'post' and int(m[1]) == last[m[3]]:
            out[name] = 'last_declared_postcondition'
        elif m[2] == 'pre':
            out[name] = 'precondition'
        elif m[2] == 'post':
            out[name] = 'intermediate_postcondition'
        else:
            out[name] = 'event_child_already_counted'
    return out


def evidence_view(record, issues=None):
    """Explicit evidence conflicts remove a point claim, not assign a new score.

    Issues must carry an audit identifier. No natural-language heuristics turn
    model prose into truth. The source record remains byte-for-byte untouched.
    """
    row = deepcopy(record)
    for name, issue in (issues or {}).items():
        if name not in contracts(row) or not issue.get('audit_id') or not issue.get('reason'):
            raise ValueError('evidence issue requires a declared criterion and auditable reason')
        row['verification'].setdefault('criterion_processing_states', {})[name] = 'disputed'
        row.setdefault('criterion_scores', {}).pop(name, None)
        for axis in row.get('quality_axes', {}).get('axes', {}).values():
            if name in axis['members']:
                axis.update(score=None, status='unknown')
                axis['missing'] = sorted(set(axis.get('missing', [])) | {name})
    return row


def _leaves(record, rules):
    scores = bounded.measured_scores(record)
    return {k: [scores[k], scores[k]] if k in scores else [0., 1.] for k in rules}


def compare(before, after, config, *, before_issues=None, after_issues=None):
    """A paired relative decision. Not family admission or a visual truth claim.

    All unknowns stay bounded. Only robustly positive gain can select a candidate.
    A known material loss rejects; a possible material loss defers. Neither
    result asks for another VLM call. Cold cost includes paid rejected attempts.
    """
    policy = manifest(config)
    if not isinstance(after.get('search_cost'), dict):
        raise ValueError('explicit complete cold search cost required, including anchor and attempted route')
    if contracts(before) != contracts(after):
        raise ValueError('source criterion contract changed between paired records')
    a, b = evidence_view(before, before_issues), evidence_view(after, after_issues)
    signal = bounded.pair_signal(a, b, config, after.get('search_cost'))
    schema = roles(contracts(a))
    av, bv = _leaves(a, schema), _leaves(b, schema)
    leaves = {k: bounded.difference(av[k], bv[k]) for k in schema}
    regressions, risks = [], []
    for name, bounds in signal['axis_gain_bounds'].items():
        item = {'scope': 'axis', 'name': name, 'gain_bounds': bounds,
                'tolerance': policy['axis_regression_tolerance']}
        if bounds[1] < -item['tolerance'] - 1e-12:
            regressions.append(item)
        elif bounds[0] < -item['tolerance'] - 1e-12:
            risks.append(item)
    for name, role in schema.items():
        if role not in policy['core_roles']:
            continue
        bounds = leaves[name]
        item = {'scope': role, 'name': name, 'gain_bounds': bounds, 'tolerance': CORE_DROP}
        # A full/core disappearance cannot be traded for prettier frames.
        if bounds[1] <= -CORE_DROP:
            regressions.append(item)
        elif bounds[0] <= -CORE_DROP:
            risks.append(item)
    q = [statistics.mean(v['bounds'][i] for v in signal['before_axes'].values()) for i in (0, 1)]
    r = [statistics.mean(v['bounds'][i] for v in signal['after_axes'].values()) for i in (0, 1)]
    gain = bounded.difference(q, r)
    cost = signal['cold_cost']
    cp = penalty(cost['after'], policy['cost_objective']) - penalty(cost['before'], policy['cost_objective'])
    net = [x - cp for x in gain]
    objective = policy['bargaining']
    primary, secondary = signal['primary_gain_bounds'], signal['nash_log_gain_bounds']
    tie = (objective['method'] == 'ks' and objective['ks_tiebreak'] and
           primary[0] >= -1e-12 and primary[1] <= 1e-12)
    decision_gain = secondary if tie else primary
    threshold = objective['min_tiebreak_gain'] if tie else objective['min_gain']
    feasible = signal['after_profile']['feasibility']
    if feasible == 'impossible':
        disposition = 'reject_cost_or_axis_floor'
    elif regressions:
        disposition = 'reject_material_regression'
    elif risks or feasible != 'guaranteed':
        disposition = 'defer_evidence'
    elif gain[1] < -policy['cost_objective']['max_quality_drop']:
        disposition = 'reject_quality_loss'
    elif gain[0] < -policy['cost_objective']['max_quality_drop']:
        disposition = 'defer_evidence'
    elif decision_gain[0] > threshold:
        disposition = 'select_candidate'
    elif decision_gain[1] <= threshold:
        disposition = 'reject_insufficient_gain'
    else:
        disposition = 'defer_evidence'
    return {'version': VERSION, 'policy_fingerprint': policy['fingerprint'],
        'disposition': disposition, 'select_candidate': disposition == 'select_candidate',
        'task_id': before['task_id'], 'seed': before['seed'],
        'before_evaluation': before.get('evaluation_id'), 'after_evaluation': after.get('evaluation_id'),
        'quality_before_bounds': q, 'quality_after_bounds': r, 'quality_gain_bounds': gain,
        'cost_adjusted_mean_gain_bounds': net, 'bargaining_signal': signal,
        'decision_gain_bounds': decision_gain, 'decision_tier': 'nash_tie' if tie else 'primary',
        'decision_threshold': threshold,
        'material_regressions': regressions, 'unresolved_material_risks': risks,
        'auxiliary_regressions': {k: {'role': schema[k], 'gain_bounds': v}
            for k, v in leaves.items() if v[1] < 0 and schema[k] in policy['auxiliary_roles']},
        'unknown_criteria': {'before': sorted(k for k,v in av.items() if v[0] != v[1]),
                             'after': sorted(k for k,v in bv.items() if v[0] != v[1])},
        'evidence_issues': {'before': before_issues or {}, 'after': after_issues or {}},
        'strict_compliance': {'before': deepcopy(before.get('acceptance')),
                              'after': deepcopy(after.get('acceptance'))},
        'qualification': 'Relative improvement conditional on saved observations, not ground truth or '
            'strict task success. Identification bounds are not confidence intervals. A diagnostic '
            'singleton is not validation admission. No scores, budgets, or frozen policies changed.'}


def validate_pairs(pairs, config, planned_pairs):
    """Frozen validation helper: planned denominator and original task support.

    Unlike a complete-record filter, interval rows remain in the denominator.
    Do not mix KS primary and Nash-tie numerical units in an average.
    """
    policy = manifest(config)
    ids = [(p['task_id'], p['seed']) for p in pairs]
    if len(set(ids)) != len(ids) or len(set(planned_pairs)) != len(planned_pairs):
        raise ValueError('duplicate validation task/seed')
    if set(ids) != set(planned_pairs):
        return {'accepted': False, 'reason': 'missing_planned_pairs'}
    if any(p['policy_fingerprint'] != policy['fingerprint'] for p in pairs):
        raise ValueError('mixed admission policies')
    if any(p['material_regressions'] or p['unresolved_material_risks'] or
           p['disposition'] in {'reject_cost_or_axis_floor', 'reject_quality_loss', 'defer_evidence'} for p in pairs):
        return {'accepted': False, 'reason': 'material_loss_or_unresolved_risk'}
    tasks = sorted({p['task_id'] for p in pairs})
    if len(tasks) < policy['min_validation_tasks']:
        return {'accepted': False, 'reason': 'insufficient_task_support'}
    tiers = {p['decision_tier'] for p in pairs}
    if len(tiers) != 1:
        return {'accepted': False, 'reason': 'mixed_bargaining_tiers'}
    values = [p['decision_gain_bounds'][0] for p in pairs]
    task_means = [statistics.mean(p['decision_gain_bounds'][0] for p in pairs if p['task_id'] == t) for t in tasks]
    se = statistics.stdev(task_means) / math.sqrt(len(task_means)) if len(task_means) > 1 else 0.
    threshold = (policy['bargaining']['min_tiebreak_gain'] if tiers == {'nash_tie'}
                 else policy['bargaining']['min_validation_gain'])
    accepted = (statistics.mean(task_means) > threshold and
                statistics.mean(task_means) - policy['gain_se_multiplier'] * se > 0 and
                sum(v > 0 for v in values) / len(values) >= policy['min_positive_seed_fraction'])
    return {'accepted': accepted, 'reason': 'supported' if accepted else 'insufficient_gain_support',
            'task_support': len(tasks), 'paired_samples': len(values), 'tier': next(iter(tiers)),
            'mean_lower_gain': statistics.mean(task_means), 'between_task_se': se,
            'qualification': 'Empirical task/seed support, not calibration of verifier accuracy.'}


def choose(before, candidate, config, *, additional_call_limit, additional_second_limit,
           family_admitted, **audit_issues):
    """One frozen proposed route and fallback; never cherry-pick a route pool.

    The caller must reserve physical budgets BEFORE generation. This pure helper
    prevents a saved expensive attempt from being deployed under a smaller cold
    budget, and retains that attempt's cost even when falling back to the anchor.
    """
    for value in (additional_call_limit, additional_second_limit):
        if not bounded.finite(value) or value < 0:
            raise ValueError('nonnegative explicit deployment budget required')
    if type(family_admitted) is not bool:
        raise ValueError('explicit frozen validation admission required')
    result = compare(before, candidate, config, **audit_issues)
    delta = result['bargaining_signal']['cold_cost']['delta']
    within_budget = (delta['calls'] <= additional_call_limit and
                     delta['generated_seconds'] <= additional_second_limit)
    selected = result['select_candidate'] and within_budget and family_admitted
    return {'version': VERSION, 'selected_evaluation_id':
                candidate.get('evaluation_id') if selected else before.get('evaluation_id'),
            'selected_candidate': selected, 'family_admitted': family_admitted,
            'within_budget': within_budget, 'pair_decision': result,
            'paid_cold_search_cost': result['bargaining_signal']['cold_cost']['after'],
            'qualification': 'Runtime selection only; inputs must precede final evaluation. '
                'Fallback does not refund an attempted generation. Budget reservation is external.'}
