"""Exact frozen pure assessment/bounds/admission functions; no I/O or main."""

def require(condition, reason):
    if not condition:
        raise ValueError(reason)

def validate_assessment(label):
    require(isinstance(label, dict), 'explicit assessment required; missing is not unknown')
    enums = {
        'preference': ('candidate', 'direct', 'tie', 'undetermined'),
        'magnitude': ('material', 'slight', 'undetermined'),
        'severe_new_failure': ('observed', 'not_observed', 'undetermined'),
        'unknown_could_reverse_preference': ('yes', 'no', 'undetermined'),
    }
    for name, choices in enums.items():
        require(label.get(name) in choices, f'invalid assessment {name}')
    require(bool(label.get('paired_evidence_basis')), 'paired evidence required, including explicit unknowns')
    if label['magnitude'] == 'material' and label['preference'] in ('candidate', 'direct'):
        require(label['unknown_could_reverse_preference'] == 'no',
                'material directional preference contradicts decisive uncertainty; reviewer must resolve explicitly')
    if label['severe_new_failure'] == 'observed':
        require(bool(label.get('severe_new_failure_evidence')), 'severe veto requires paired evidence')

def bounds(label):
    """Exactly the frozen analysis_core.bounds semantics; no outcome threshold changes."""
    if label is None or label['preference'] == 'undetermined':
        return [-1, 1]
    if label['magnitude'] != 'material':
        return [0, 0]
    return {'candidate': [1, 1], 'direct': [-1, -1], 'tie': [0, 0]}[label['preference']]

def pair_label_bounds(label):
    require(label.get('preference') in ('carry', 'repair_goal', 'tie', 'unknown'), 'invalid final carry-goal preference')
    require(label.get('magnitude') in ('material', 'slight', 'undetermined'), 'invalid final carry-goal magnitude')
    require(bool(label.get('paired_evidence_basis')), 'directly observed final carry-goal evidence required')
    if label['magnitude'] == 'material' and label['preference'] in ('carry', 'repair_goal'):
        require(label.get('unknown_could_reverse_preference', 'no') == 'no',
                'material carry-goal preference contradicts decisive uncertainty')
    if label['preference'] == 'unknown':
        return [-1, 1]
    if label['magnitude'] != 'material':
        return [0, 0]
    return {'carry': [1, 1], 'repair_goal': [-1, -1], 'tie': [0, 0]}[label['preference']]

def decide(assessment, extra_calls, extra_seconds, *,
           call_cap=4, seconds_cap=24, provider_terminal=False):
    if type(extra_calls) is not int or extra_calls < 0:
        raise ValueError("Exact nonnegative generation calls are required")
    if type(extra_seconds) not in (int, float) or not 0 <= extra_seconds < float("inf"):
        raise ValueError("Exact finite generation seconds are required")
    affordable = extra_calls <= call_cap and extra_seconds <= seconds_cap
    quality = None
    if provider_terminal:
        reason = "provider_terminal_no_reevaluation"
    elif assessment is None:
        reason = "not_measured"
    else:
        preference = assessment["preference"]
        magnitude = assessment["magnitude"]
        severe = assessment["severe_new_failure"]
        uncertain = assessment["unknown_could_reverse_preference"]
        if preference not in ("candidate", "direct", "tie", "undetermined"):
            raise ValueError("Unknown preference")
        if magnitude not in ("material", "slight", "undetermined"):
            raise ValueError("Unknown magnitude")
        if severe not in ("observed", "not_observed", "undetermined"):
            raise ValueError("Unknown severe-failure state")
        if uncertain not in ("yes", "no", "undetermined"):
            raise ValueError("Unknown uncertainty state")
        if severe == "observed":
            if not assessment.get("severe_new_failure_evidence"):
                raise ValueError("A severe-failure veto requires paired evidence")
            quality, reason = False, "reject_severe_new_failure"
        elif preference == "direct":
            quality, reason = False, "retain_direct_preferred"
        elif preference == "tie" or (preference == "candidate" and magnitude == "slight"):
            quality, reason = False, "retain_direct_no_material_gain"
        elif preference == "undetermined":
            reason = assessment.get("defer_reason", "defer_evidence")
        elif severe == "undetermined" or uncertain != "no":
            reason = "defer_decisive_uncertainty"
        elif (not assessment.get("paired_evidence_basis")
              or not assessment.get("why_gain_dominates")
              or assessment.get("tradeoff_coverage") != "explicit"):
            reason = "defer_missing_tradeoff_evidence"
        elif magnitude == "material":
            quality, reason = True, "material_relative_quality_improvement"
        else:
            reason = "defer_magnitude"
    return {
        "quality_admitted": quality,
        "quality_reason": reason,
        "budget_affordable": affordable,
        "select_candidate": quality is True and affordable,
        "selection_reason": (
            "candidate" if quality is True and affordable
            else "budget_limit" if quality is True else reason),
        "task_success_claimed": False,
        "family_gate_used": False,
        "per_axis_non_regression_required": False,
    }
