"""Shared code identity and value-redacted protocol mismatch diagnostics."""
from pathlib import Path

from evovideo_skill.research_subgraphs import stable_hash


def code_fingerprint():
    # Identical calculation for the importer and production CLI. Do not omit
    # verifier/generation modules merely to make a checkpoint compatible.
    return stable_hash({p.name: stable_hash(p.read_bytes().hex())
                        for p in Path(__file__).parent.glob('*.py')})


def changed_fields(before, after, prefix=''):
    if isinstance(before, dict) and isinstance(after, dict):
        result = []
        for key in sorted(before.keys() | after.keys()):
            path = f'{prefix}.{key}' if prefix else key
            if key not in before or key not in after:
                result.append(path)
            else:
                result.extend(changed_fields(before[key], after[key], path))
        return result
    return [] if before == after else [prefix]


def mismatch_report(saved, current, checkpoint_hash):
    return {'status': 'protocol_mismatch', 'model_calls': 0, 'generation_calls': 0,
            'saved_protocol_matches_checkpoint': stable_hash(saved) == checkpoint_hash,
            'changed_fields': changed_fields(saved, current),
            'saved_protocol_hash': stable_hash(saved),
            'current_protocol_hash': stable_hash(current),
            'qualification': 'Field names only; values and credentials omitted. '
                             'Saved checkpoint, evidence and budgets were not changed.'}
