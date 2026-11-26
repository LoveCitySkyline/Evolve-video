#!/usr/bin/env python3
"""Offline comparison of evidence-aware admission with the frozen study gates.

Runs against a hash-pinned training snapshot. Refuses network, subprocesses,
source writes, policy freezing, validation/test outcomes, and existing outputs.
"""
import argparse
from collections import Counter
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys

sys.dont_write_bytecode = True


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def guard(output):
    def allowed(p):
        return isinstance(p, (str, bytes, os.PathLike)) and Path(os.fsdecode(p)).resolve().is_relative_to(output)
    def hook(event, args):
        if event in {'socket.connect', 'socket.connect_ex', 'socket.getaddrinfo',
                     'subprocess.Popen', 'os.system', 'os.exec', 'os.posix_spawn'}:
            raise RuntimeError('offline replay prohibits network/process calls: ' + event)
        if event == 'open':
            path, mode, flags = args
            writing = (isinstance(mode, str) and any(x in mode for x in 'wax+')) or (
                isinstance(flags, int) and flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND))
            if writing and not allowed(path):
                raise RuntimeError('offline replay prohibits source writes: ' + str(path))
        if event in {'os.mkdir', 'os.remove', 'os.rmdir', 'os.rename', 'os.link', 'os.symlink', 'os.chmod', 'os.truncate'}:
            paths = args[:2] if event in {'os.rename', 'os.link', 'os.symlink'} else args[:1]
            if any(not allowed(x) for x in paths):
                raise RuntimeError('offline replay prohibits source mutation: ' + event)
    sys.addaudithook(hook)


def load_overlay(name, file):
    spec = importlib.util.spec_from_file_location(name, file)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    package, attr = name.rsplit('.', 1)
    setattr(sys.modules[package], attr, module)
    return module


def snapshot_rows(snapshot):
    """Accept both explicit rows and the original hash-pinned 35-case audit."""
    if 'rows' in snapshot:
        if 'source_hashes' in snapshot:
            raise ValueError('ambiguous snapshot schema')
        return snapshot['rows']
    hashes = snapshot.get('source_hashes')
    if not isinstance(hashes, dict) or not hashes:
        raise ValueError('snapshot has no pinned source files')
    if len(hashes) != len(snapshot.get('records', [])):
        raise ValueError('snapshot record/hash counts differ')
    return [{'file': path, 'sha256': digest} for path, digest in sorted(hashes.items())]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--study-dir', type=Path, required=True)
    p.add_argument('--snapshot-audit', type=Path, required=True)
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--module-dir', type=Path, help='isolated source overlay, never installed into running study')
    args = p.parse_args()
    output = args.output_dir.resolve()
    study = args.study_dir.resolve()
    root = study.parent.parent / 'outputs/scaled_routes_20261018'
    if output.exists() or output.is_relative_to(root) or output.is_relative_to(study):
        p.error('use a new output directory outside the running experiment and code')
    output.mkdir(parents=True)
    guard(output)
    sys.path.insert(0, str(study))
    import study as s
    import policy as legacy
    s.verify_frozen()
    if args.module_dir:
        for name in ('conditioning_partial_bargaining', 'conditioning_admission'):
            load_overlay('evovideo_skill.' + name, args.module_dir / (name + '.py'))
    from evovideo_skill import conditioning_admission as admission
    snapshot = json.loads(args.snapshot_audit.read_text())
    cfg = s.config()
    taskmap = {t.task_id: t for t in s.task_list()}
    cache, hashes = {}, {}
    for item in snapshot_rows(snapshot):
        path = (s.ROOT / item['file']).resolve()
        if not path.is_relative_to(s.ROOT.resolve()) or sha(path) != item['sha256']:
            raise ValueError('input snapshot changed or escaped source directory')
        row = json.loads(path.read_text())
        if taskmap[row['task_id']].metadata['split'] != 'train' or '/records/runtime/' not in str(path):
            raise ValueError('only training runtime records are allowed')
        key = (row['task_id'], row['seed'], row['core_route'])
        if key in cache:
            raise ValueError('duplicate snapshot record')
        cache[key] = row
        hashes[str(path)] = item['sha256']
    if 'ids' in snapshot:
        actual_ids = {task + '__' + str(seed) for task, seed, route in cache}
        if actual_ids != set(snapshot['ids']):
            raise ValueError('snapshot case set differs from pinned IDs')
    results, errors = [], []
    for (task, seed, route), after in sorted(cache.items()):
        if route == 'direct':
            continue
        before = cache.get((task, seed, 'direct'))
        if before is None:
            errors.append({'task': task, 'seed': seed, 'route': route, 'error': 'missing_direct'})
            continue
        try:
            old = legacy.runtime_pass(before, after)
            new = admission.compare(before, after, cfg)
            results.append({'task': task, 'seed': seed, 'route': route,
                            'original_runtime_pass': old, 'revised': new})
        except (ValueError, KeyError, TypeError) as exc:
            errors.append({'task': task, 'seed': seed, 'route': route,
                           'error': type(exc).__name__ + ': ' + str(exc)})
    if any(sha(path) != value for path,value in hashes.items()):
        raise RuntimeError('input changed during replay; output cannot be interpreted')
    summary = {'purpose': 'offline_training_admission_revision_not_validation_or_visual_truth',
        'protocol': admission.manifest(cfg), 'snapshot_sha256': sha(args.snapshot_audit),
        'records': len(cache), 'paired_comparisons': len(results), 'errors': errors,
        'new_status_counts': dict(Counter(x['revised']['disposition'] for x in results)),
        'old_passes': sum(x['original_runtime_pass'] for x in results),
        'new_passes': sum(x['revised']['select_candidate'] for x in results),
        'newly_selectable': [{'task': x['task'], 'seed': x['seed'], 'route': x['route'],
            'quality_gain_bounds': x['revised']['quality_gain_bounds'],
            'cost_delta': x['revised']['bargaining_signal']['cold_cost']['delta'],
            'auxiliary_regressions': x['revised']['auxiliary_regressions']}
            for x in results if x['revised']['select_candidate'] and not x['original_runtime_pass']],
        'model_calls': 0, 'generation_calls': 0, 'active_study_changed': False,
        'source_scores_changed': False, 'policy_frozen': False,
        'qualification': 'Post-development protocol revision with legacy control. No claim of '
            'independent accuracy or test improvement. Unknown remains unknown. The running '
            'study, old admission, budget ledgers and source scores were not modified.'}
    for name, value in [('summary.json',summary), ('pairs.json',results),
                         ('input_hashes.json',hashes)]:
        (output/name).write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({k:v for k,v in summary.items() if k not in {'protocol','newly_selectable'}},ensure_ascii=False))
    for x in summary['newly_selectable']:
        print(json.dumps(x,ensure_ascii=False))


if __name__ == '__main__':
    main()
