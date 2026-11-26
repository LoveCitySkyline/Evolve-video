"""Prospective anonymous gate-return lint, not a judge, decoder or gate.

Run at the original reviewer's submission boundary, before immutable sealing.
Never repairs text, promotes unknowns, reads a private route map or writes inputs.
Historical sealed returns must remain historical and must not be resubmitted.
"""
import argparse
import hashlib
import json
from pathlib import Path

SPELLINGS = frozenset({'explicit', 'not_explicit', 'unknown'})


def parse(raw):
    def unique(items):
        out = {}
        for key, value in items:
            if key in out:
                raise ValueError('duplicate JSON key')
            out[key] = value
        return out
    return json.loads(raw, object_pairs_hook=unique,
                      parse_constant=lambda _: (_ for _ in ()).throw(ValueError('nonfinite JSON')))


def validate(raw):
    doc = parse(raw)
    if not isinstance(doc, dict) or doc.get('role') != 'gate':
        raise ValueError('anonymous gate producer return required; final labels are out of scope')
    comparisons = doc.get('comparisons')
    if not isinstance(comparisons, dict) or not comparisons:
        raise ValueError('nonempty anonymous comparisons required')
    for pair, assessment in comparisons.items():
        if not isinstance(pair, str) or not pair or not isinstance(assessment, dict):
            raise ValueError('invalid anonymous comparison')
        value = assessment.get('tradeoff_coverage')
        if not isinstance(value, str) or value not in SPELLINGS:
            raise ValueError('tradeoff_coverage must be exactly explicit, not_explicit, or unknown; '
                             'the original reviewer must encode their own coverage assessment '
                             'before sealing; no automatic narrative conversion is allowed')
        if value == 'explicit' and not any(
                isinstance(assessment.get(field), str) and assessment[field].strip()
                for field in ('paired_evidence_basis', 'reason', 'why_gain_dominates')):
            raise ValueError('explicit coverage requires written evidence, never an inferred label')
    return {'status': 'PASS_ENCODING_ONLY_NOT_ADMISSION',
            'input_sha256': hashlib.sha256(raw).hexdigest(),
            'comparison_count': len(comparisons), 'input_modified': False,
            'quality_or_success_inferred': False, 'gate_threshold_changed': False,
            'original_authenticity_and_full_schema_checks_still_required': True}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('prospective_gate_return')
    args = parser.parse_args()
    path = Path(args.prospective_gate_return)
    if path.is_symlink() or not path.is_file():
        raise ValueError('regular producer return file required')
    raw = path.read_bytes()
    result = validate(raw)
    if path.read_bytes() != raw:
        raise ValueError('producer return changed during validation')
    print(json.dumps(result))
