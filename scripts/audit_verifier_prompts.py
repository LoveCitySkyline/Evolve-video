"""Compare saved provider system prompts with the current compiler, without API calls.

This is a request-interface audit, not a replay of scores or visual validation.
Original runs, evidence and scores are never modified.
"""
import argparse
from collections import Counter
import json
from pathlib import Path

from evovideo_skill.verifier_prompting import VERSION, compile_prompt


def audit(root):
    root = Path(root).resolve()
    rows, issues = [], []
    for path in sorted(root.glob('**/requests/*.json')):
        try:
            data = json.loads(path.read_text())
            if not isinstance(data, dict) or not isinstance(data.get('system'), str):
                continue
            # Atomic review instructions are already in saved legacy prompts. Do not
            # claim a faithful hypothetical compilation for unsupported old interfaces.
            system, meta = compile_prompt(data.get('prompt', {}), data['system'],
                                          data.get('response_contract_instructions', ''))
            if 'response_contract_instructions' not in data and meta['route'] not in (
                    'isolated_observations', 'legacy', 'physical_motion', 'assessment_patch'):
                # Old audits did not record the separate atomic-review extension.
                # Preserve them rather than silently drop an unknown extension.
                system, meta['route'] = data['system'], 'historical_extension_unavailable'
            old = data.get('prompt_compilation', {})
            rows.append({'file': str(path.relative_to(root)),
                'model': data.get('model'), 'saved_prompt_protocol': old.get('protocol'),
                'route': meta['route'], 'saved_system_bytes': len(data['system'].encode()),
                'candidate_system_bytes': len(system.encode()),
                'system_changed': system != data['system'],
                'image_count': data.get('image_count'), 'video_count': data.get('video_count')})
        except (ValueError, OSError, TypeError, AttributeError) as exc:
            issues.append({'file': str(path.relative_to(root)), 'error_type': type(exc).__name__})
    return {'purpose': 'offline_prompt_interface_audit_not_visual_validation',
        'protocol': VERSION, 'model_calls': 0, 'generation_calls': 0,
        'request_count': len(rows), 'routes': dict(Counter(r['route'] for r in rows)),
        'saved_system_bytes': sum(r['saved_system_bytes'] for r in rows),
        'candidate_system_bytes': sum(r['candidate_system_bytes'] for r in rows),
        'requests': rows, 'read_issues': issues,
        'qualification': 'System-text bytes only, not token usage or media cost. Historical fallback '
            'routes retain their saved instructions. This neither changes scores nor proves visual accuracy.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    args = parser.parse_args()
    if not args.run_dir.is_dir():
        parser.error('run directory does not exist')
    print(json.dumps(audit(args.run_dir), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
