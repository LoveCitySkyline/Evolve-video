"""Exact pure functions extracted from the frozen heldout scorer. No I/O."""
from collections import Counter
from fractions import Fraction

def need(ok, message):
    if not ok: raise ValueError(message)

def endpoint(row):
    fields = ('confirmed_success', 'confirmed_failure', 'unresolved')
    need(all(type(row[k]) is bool for k in fields) and sum(row[k] for k in fields) == 1, 'original strict disposition partition')
    return 'S' if row['confirmed_success'] else 'F' if row['confirmed_failure'] else 'U'

def metric_bounds(metric):
    counts = metric['counts']; need(set(counts) <= {'pass', 'fail', 'uncertain'}, 'original status vocabulary')
    need(all(type(x) is int and x >= 0 for x in counts.values()), 'original criterion counts')
    n = sum(counts.values()); need(n > 0, 'nonempty original criterion category')
    low = Fraction(counts.get('pass', 0), n)
    high = Fraction(counts.get('pass', 0) + counts.get('uncertain', 0), n)
    need(abs(float(low) - metric['lower_bound']) < 1e-12, 'original category lower bound differs')
    return low, high

def summarize(rows):
    labels = Counter(endpoint(r) for r in rows); categories = sorted({k for r in rows for k in r['metrics']})
    all_criterion = []; category_balanced = []; n = len(rows)
    for row in rows:
        ms = row['metrics']; pairs = [metric_bounds(m) for m in ms.values()]
        total = sum(sum(m['counts'].values()) for m in ms.values())
        passes = sum(m['counts'].get('pass', 0) for m in ms.values())
        unknown = sum(m['counts'].get('uncertain', 0) for m in ms.values())
        all_criterion.append((Fraction(passes, total), Fraction(passes + unknown, total)))
        category_balanced.append(tuple(sum(p[i] for p in pairs) / len(pairs) for i in (0, 1)))
    def mean(pairs): return {'lower': float(sum(p[0] for p in pairs) / len(pairs)), 'upper': float(sum(p[1] for p in pairs) / len(pairs))}
    return {'N': n, 'strict': {k: labels[k] for k in ('S', 'F', 'U')},
            'strict_success_bounds': {'lower': labels['S'] / n, 'upper': (labels['S'] + labels['U']) / n},
            'all_criteria_case_mean': mean(all_criterion), 'equal_category_case_mean': mean(category_balanced),
            'category_case_means': {k: {'N': sum(k in r['metrics'] for r in rows),
                 **mean([metric_bounds(r['metrics'][k]) for r in rows if k in r['metrics']])} for k in categories},
            'judgment_absent_count_preserved': sum(not r['judgment_present'] for r in rows)}
