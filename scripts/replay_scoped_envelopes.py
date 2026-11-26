"""Zero-request sidecar replay of redundant scope metadata in a fixed canary.

Never rewrites a source run, retries a model, changes a budget, or admits a route.
Only failed fixed-window components of global criteria may be reconstructed.
Existing full-view judgments and all other criterion observations stay fixed.
"""
import argparse
from collections import Counter
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

from evovideo_skill.conditioning_verifier import parse_judgment, combine_window_judgments
from evovideo_skill.scoped_judgment import project, normalize_envelope, is_scoped
from evovideo_skill.models import VideoTask, VideoArtifact
from evovideo_skill.story_contracts import acceptance_report
from evovideo_skill.evaluation_report import scorecard

VERSION = 'saved-scope-envelope-replay-v1'


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def recover_group(folder, group, repeat):
    attempts = []
    for attempt in (0, 1):
        request = folder / f'group-{group:03d}-repeat-{repeat}.request-{attempt}.json'
        response = folder / (f'group-{group:03d}-repeat-{repeat}' +
                            ('.raw.json' if attempt == 0 else '.correction-1.raw.json'))
        if not request.exists() or not response.exists():
            continue
        req, raw = read(request), read(response)
        rules, manifest = req['criteria'], req['evidence_manifest']
        audit = dict(request=str(request), response=str(response),
                     request_sha256=sha(request), response_sha256=sha(response), attempt=attempt)
        try:
            if (not is_scoped(rules) or not all(r.get('window_component_of_global')
                    and not r.get('fact_contract') for r in rules.values())
                    or req.get('identity_contract')):
                raise ValueError('outside independent global-window component replay scope')
            if set(raw) != {'criteria', 'segment_id'}:
                raise ValueError('not the exact redundant-scope envelope defect')
            normalized = normalize_envelope(raw, rules, manifest)
            rows = parse_judgment(project(normalized, rules, manifest), rules,
                                  manifest['windows'], manifest)
            if any(row.get('scope_issues') or row.get('fact_conflicts') for row in rows.values()):
                raise ValueError('remaining semantic integrity issue')
            audit.update(status='validated', changed_fields=['/segment_id'],
                         judgment_content_changed=False)
            attempts.append(audit)
            # First valid saved attempt, regardless of score. No best-of selection.
            return rows, rules, attempts
        except (ValueError, KeyError, TypeError) as exc:
            audit.update(status='not_recoverable', error=str(exc))
            attempts.append(audit)
    return {}, {}, attempts


def replay_case(observation, task):
    original = observation['evaluation']
    result = deepcopy(original)
    meta = result['verification_metadata']
    folder = Path(meta['judgment_path'])
    changes, attempts, affected = [], [], set()
    for failure in meta.get('response_format_failures', []):
        group, repeat = failure['group'], failure.get('repeat', 0)
        rows, rules, audit = recover_group(folder, group, repeat)
        attempts.extend(audit)
        for name, recovered in rows.items():
            previous = result['criterion_observations'][name][repeat]
            if (previous.get('aggregation_source') != 'host_full_and_fixed_windows'
                    or meta.get('criterion_processing_states', {}).get(name) != 'invalid_response'):
                raise ValueError('cannot replace a committed/non-format observation')
            components = deepcopy(previous['fixed_window_judgments'])
            index = rules[name]['story_shot_index']
            positions = [i for i, span in enumerate(meta['windows']) if span['segment_id'] == index]
            if len(positions) != 1:
                raise ValueError('ambiguous component index')
            position = positions[0]
            if components[position].get('processing_status') != 'invalid_response':
                raise ValueError('component was not a format failure')
            components[position] = recovered
            rule = meta['effective_criterion_contracts'][name]
            combined = combine_window_judgments(previous['full_video_judgment'], components,
                meta['windows'], aggregation=rule.get('aggregation', 'mean')
                if rule.get('fixed_window_coverage') else 'minimum_over_segments')
            result['criterion_observations'][name][repeat] = combined
            affected.add(name)
            changes.append({'criterion': name, 'group': group, 'repeat': repeat,
                'segment_id': index, 'recovered_status': recovered['status'],
                'recovered_score': recovered['score']})
    for name in sorted(affected):
        rows = result['criterion_observations'][name]
        # The saved fixed comparison uses one base observation. Do not invent
        # cross-repeat agreement or overwrite a genuine semantic dispute.
        if len(rows) != 1 or name in meta.get('disagreement_criteria', []):
            raise ValueError('replay requires the original single-observation contract')
        row = rows[0]
        valid = row['status'] == 'observed' and not row.get('scope_issues')
        meta['criterion_processing_states'][name] = ('measured' if valid else
            'invalid_response' if row.get('processing_status') == 'invalid_response' else 'insufficient_evidence')
        if valid:
            meta['unobserved_criteria'] = [n for n in meta['unobserved_criteria'] if n != name]
            result['criterion_scores'][name] = row['score']
            result['criterion_evidence'][name] = row['evidence']
    result['evaluation_status'] = ('needs_review' if meta.get('unobserved_criteria')
        or meta.get('disagreement_criteria') or meta.get('scope_issues') else 'complete')
    meta['processing_summary'] = dict(Counter(meta['criterion_processing_states'].values()))
    artifact = VideoArtifact('offline-envelope-replay', task.task_id, task.prompt,
                            task.mode, [], [], {'vlm_evaluation': result})
    acceptance = acceptance_report(task, artifact)
    card = scorecard(result, acceptance, observation['source'].get('generation_cost'))
    # Emit diagnostics only, not an ingestible replacement evaluation/record.
    return {'case_id': observation['source']['case_id'], 'source_judgment': str(folder),
        'original_status': original['evaluation_status'],
        'reconstructed_status': result['evaluation_status'],
        'original_acceptance': observation['acceptance']['status'],
        'reconstructed_acceptance': acceptance['status'],
        'remaining_unobserved': meta.get('unobserved_criteria', []),
        'remaining_disputed': meta.get('disagreement_criteria', []),
        'processing_summary': meta['processing_summary'], 'changes': changes, 'attempts': attempts,
        'criterion_mean_quality_bounds_diagnostic_only': card['quality_bounds'],
        'quality_axes': card['quality_axes'], 'acceptance_checks': acceptance['checks'],
        'new_independent_observations': 0}


def run(source, output):
    source, output = Path(source).resolve(), Path(output).resolve()
    protocol = read(source/'protocol.json')
    original_run = Path(protocol['source_run']).resolve()
    if any(output == p or p in output.parents for p in (source, original_run)):
        raise ValueError('output must be separate from both frozen runs')
    if output.exists() and any(output.iterdir()):
        raise ValueError('use a new empty sidecar output directory')
    protected = [source/'protocol.json', source/'request_budget.json', source/'state.json',
        original_run/'frozen_policy.json', original_run/'jobs.json',
        *original_run.glob('worker*/checkpoint.json'),
        *original_run.glob('worker*/verifier/auto_review_budget.json')]
    protected += list((source/'observations').glob('*.json'))
    before = {str(p): sha(p) for p in protected}
    rows = []
    with patch('socket.socket.connect', side_effect=RuntimeError('network forbidden in offline replay')):
        for item in protocol['videos']:
            if sha(item['video']) != item['sha256']:
                raise ValueError('saved candidate changed')
            task = VideoTask(**protocol['tasks'][item['task_id']])
            rows.append(replay_case(read(source/'observations'/(item['case_id']+'.json')), task))
    if before != {str(p): sha(p) for p in protected}:
        raise ValueError('source or protected budget changed during replay')
    report = {'protocol': VERSION, 'source_protocol': protocol['verifier_protocol'],
        'purpose': 'offline_compatibility_reconstruction_not_new_visual_validation_or_admission',
        'model_calls': 0, 'generation_calls': 0, 'source_and_budget_hashes_unchanged': before,
        'original_status_counts': dict(Counter(r['original_status'] for r in rows)),
        'reconstructed_status_counts': dict(Counter(r['reconstructed_status'] for r in rows)),
        'videos': rows, 'qualification': 'Same saved responses, first valid attempt, unchanged full-view '
        'judgments and other criteria. No original scores or frozen policy changed; recovered format '
        'coverage is not accuracy/repeatability evidence. No new decisions or admission are made.'}
    output.mkdir(parents=True, exist_ok=True)
    (output/'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--canary-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    result = run(args.canary_dir, args.output_dir)
    print(json.dumps({k: result[k] for k in ('protocol', 'model_calls', 'generation_calls',
        'original_status_counts', 'reconstructed_status_counts')}, ensure_ascii=False, indent=2))
    for row in result['videos']:
        print(row['case_id'], row['reconstructed_status'], row['reconstructed_acceptance'], row['remaining_unobserved'])
