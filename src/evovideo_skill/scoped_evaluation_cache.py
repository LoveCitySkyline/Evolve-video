"""Reuse one measurement of identical scoped evidence, never a preferred score.

Initial groups use the exact attached image sequence. Enhanced review additionally
requires the original decoded frames in the scope, including authorized prior
context. Full-video observations and independent repeated assessments bypass this
cache. Entries live under the verifier root (run/phase), not a global score store.
Terminal processing failures and review abstentions are sealed separately from
visual observations; they never acquire a numerical quality score through reuse.
"""
from copy import deepcopy
import base64
import hashlib
import json
from pathlib import Path
import subprocess

from evovideo_skill.h3_api import portable_interprocess_lock, probe_media
from evovideo_skill.research_protocol import write_json
from evovideo_skill.research_subgraphs import stable_hash

VERSION = 'immutable-scoped-measurements-v2'


def scope(subset):
    indices = {r.get('story_shot_index') for r in subset.values()}
    return next(iter(indices)) if len(indices) == 1 and type(next(iter(indices))) is int else None


def enabled(owner, subset):
    return (getattr(owner, 'cache_enabled', False) and owner.profile.get('repeats') == 1
            and scope(subset) is not None)


def semantic_manifest(manifest):
    # Remove ONLY extraction/provenance identifiers. Timestamps, sampling policy,
    # references, previous boundaries, image hashes and unknown fields stay keyed.
    ignored = {'candidate_hash', 'candidate_source_hash', 'candidate_duration_seconds',
               'full_candidate_label', 'media_file', 'sampled_media_file', 'sampled_media_hash'}
    def clean(value):
        if isinstance(value, dict):
            return {k: clean(v) for k, v in value.items() if k not in ignored}
        if isinstance(value, list):
            return [clean(v) for v in value]
        return value
    return clean(manifest)


def context(owner):
    from evovideo_skill.conditioning_verifier import VERIFIER_PROTOCOL_VERSION
    from evovideo_skill.verifier_prompting import fingerprint
    from evovideo_skill.verifier_review import VERSION as REVIEW_VERSION
    return {'cache_protocol': VERSION, 'verifier_protocol': VERIFIER_PROTOCOL_VERSION,
            'prompt_fingerprint': fingerprint(), 'review_protocol': REVIEW_VERSION,
            'observation_protocol': owner.observation_protocol, 'profile': owner.profile,
            'phase': owner.root.name, 'extension': owner.response_contract_instructions}


def entry_path(owner, stage, key):
    return owner.root / 'scoped_measurements' / stage / key / 'entry.json'


def load(path, key):
    if not path.exists():
        return None
    data = json.loads(path.read_text())
    if data.get('key') != key or data.get('protocol') != VERSION or data.get('checksum') != stable_hash(data.get('value')):
        raise ValueError(f'scoped measurement cache integrity failure: {path}')
    return data['value']


def save(path, key, value):
    write_json(path, {'protocol': VERSION, 'key': key, 'checksum': stable_hash(value), 'value': value})


def reuse_rows(rows, receipt):
    result = deepcopy(rows)
    for row in result.values():
        row['evaluation_reuse'] = deepcopy(receipt)
    return result


def validate(rows, subset, spans, manifest):
    from evovideo_skill.conditioning_verifier import parse_judgment
    from evovideo_skill.verifier_facts import fact_conflicts
    parse_judgment({'criteria': rows}, subset, spans, manifest)
    if fact_conflicts({n: [r] for n, r in rows.items()}):
        raise ValueError('scoped cache cannot reuse internally conflicting facts')


def processing_unavailable(row):
    return (row.get('processing_status') in {'invalid_response', 'score_unresolved'}
            or row.get('observation_source') == 'response_format_failure')


def validate_processing_result(rows, subset, spans, manifest):
    """Validate a host failure envelope without treating it as a VLM answer."""
    from evovideo_skill.conditioning_verifier import required_segment_ids
    if set(rows) != set(subset):
        raise ValueError('terminal processing result must cover its dependency group')
    valid = {}
    for name, row in rows.items():
        if not processing_unavailable(row):
            valid[name] = row
            continue
        segments = row.get('segments', [])
        ids = [s.get('segment_id') for s in segments]
        required = required_segment_ids(name, subset[name], spans)
        if (row.get('status') != 'unobserved' or row.get('score') is not None
                or not segments or len(set(ids)) != len(ids) or set(required) - set(ids)
                or any(s.get('score') is not None
                       or s.get('status') not in {'unobserved', 'not_applicable'} for s in segments)
                or any(s.get('status') != 'unobserved' for s in segments if s['segment_id'] in required)):
            raise ValueError('terminal processing result cannot contain an inferred quality score')
    if valid:
        validate(valid, {n: subset[n] for n in valid}, spans, manifest)


def observe(owner, path, payload, evidence, operation, subset, spans, observe_uncached):
    """Keep a complete dependency group atomic, including valid low/unknown values."""
    if not enabled(owner, subset) or owner.response_contract_instructions:
        return observe_uncached(path, payload, evidence, operation, subset, spans)
    manifest = payload.get('evidence_manifest', {})
    view = manifest.get('evaluation_view', {})
    if view.get('kind') != 'fixed_window_clip' or view.get('segment_id') != scope(subset):
        return observe_uncached(path, payload, evidence, operation, subset, spans)
    if view.get('input_representation') != 'timestamped_images':
        if not view.get('sampled_media_file'):
            # Historical/diagnostic inputs without a materialized clip cannot
            # establish a shared media identity. Keep their original validator.
            return observe_uncached(path, payload, evidence, operation, subset, spans)
        frame_lock = owner.root / 'locks' / ('scope-frames-' + stable_hash(view.get('sampled_media_hash')) + '.lock')
        with portable_interprocess_lock(frame_lock, 3600):
            evidence, manifest = owner.fixed_window_input(evidence, manifest)
    # The same clip container can produce different decoded images; use actual
    # attached bytes, labels and order. References remain part of the signature.
    media = [{'label': label, 'mime': m['mime'],
              'sha256': hashlib.sha256(base64.b64decode(m['data'], validate=True)).hexdigest()}
             for label, m in evidence]
    if not media or not any(m['mime'].startswith('image/') for m in media):
        return observe_uncached(path, payload, evidence, operation, subset, spans)
    prepared = {**payload, 'evidence_manifest': manifest}
    signature = {**deepcopy(prepared), 'evidence_manifest': semantic_manifest(manifest)}
    key = stable_hash([context(owner), signature, subset, spans, media])
    # Record why two requests can/cannot share a measurement without publishing
    # media bytes. Provenance is not evidence identity, but all actual inputs are.
    write_json(path.with_suffix('.measurement-key.json'), {
        'protocol': VERSION, 'key': key, 'scope': scope(subset),
        'context_hash': stable_hash(context(owner)), 'task_hash': stable_hash(payload.get('original_task')),
        'rules_hash': stable_hash(subset), 'timeline_hash': stable_hash(spans),
        'manifest_hash': stable_hash(semantic_manifest(manifest)), 'media': media,
        'candidate_hash': manifest.get('candidate_hash')})
    cache = entry_path(owner, 'initial', key)
    from evovideo_skill.verifier_facts import with_fact_contract
    rules = with_fact_contract(subset, payload.get('original_task', {}))
    from evovideo_skill.review_observations import enabled as uses_shared_facts, compile_plan
    if uses_shared_facts(rules):
        rules = compile_plan(rules, payload.get('original_task', {}), spans, manifest,
                             protocol=owner.observation_protocol)['rules']
    with portable_interprocess_lock(cache.with_suffix('.lock'), 3600):
        cached = load(cache, key)
        if cached is not None:
            receipt = {'protocol': VERSION, 'stage': 'initial', 'key': key,
                'origin': cached['origin'], 'cache_entry': str(cache),
                'current_candidate_hash': manifest.get('candidate_hash'),
                'additional_model_calls': 0, 'independent_observation': False}
            if cached.get('outcome') == 'format_failure':
                # A terminal evaluator failure is NOT a measured low score.
                # Retain it (and its independently valid siblings) rather than
                # buying another chance at a convenient answer for another route.
                valid = cached['valid_observations']
                if valid:
                    validate(valid, {n: rules[n] for n in valid}, spans, manifest)
                from evovideo_skill.conditioning_verifier import VerifierFormatError
                receipt['outcome'] = 'format_failure'
                write_json(path.with_suffix('.request-0.json'), {**prepared, 'measurement_reuse': receipt})
                write_json(path.with_suffix('.reuse.json'), receipt)
                failure = VerifierFormatError(cached['error'])
                failure.valid_observations = deepcopy(valid)
                failure.scoped_measurement_id = key
                failure.evaluation_reuse = receipt
                raise failure
            if cached.get('outcome') == 'processing_unavailable':
                validate_processing_result(cached['rows'], rules, spans, manifest)
                receipt['outcome'] = 'processing_unavailable'
            else:
                validate(cached['rows'], rules, spans, manifest)
            rows = reuse_rows(cached['rows'], receipt)
            # Host request plan for existing diagnostic tools. The receipt marks
            # it as a reuse; no provider request/raw answer is fabricated here.
            write_json(path.with_suffix('.request-0.json'), {**prepared, 'measurement_reuse': receipt})
            write_json(path, {'criteria': rows})
            write_json(path.with_suffix('.reuse.json'), receipt)
            print(f'[conditioning verifier] reused scoped group={scope(subset)} key={key[:12]}', flush=True)
            return rows
        # Transport/local failures still propagate without a terminal judgment.
        # Exhausted format correction is a distinct, immutable processing result.
        from evovideo_skill.conditioning_verifier import VerifierFormatError
        try:
            rows = observe_uncached(path, prepared, evidence, operation, subset, spans)
        except VerifierFormatError as failure:
            valid = deepcopy(getattr(failure, 'valid_observations', {}))
            if valid:
                validate(valid, {n: rules[n] for n in valid}, spans, manifest)
            failure.scoped_measurement_id = key
            save(cache, key, {'outcome': 'format_failure', 'error': str(failure),
                'valid_observations': valid, 'origin': str(path), 'operation': operation})
            raise
        unavailable = any(processing_unavailable(r) for r in rows.values())
        if unavailable:
            validate_processing_result(rows, rules, spans, manifest)
        else:
            validate(rows, rules, spans, manifest)
        for row in rows.values():
            row['scoped_measurement_id'] = key
        save(cache, key, {'outcome': 'processing_unavailable' if unavailable else 'measurement',
                         'rows': rows, 'origin': str(path), 'operation': operation})
        return rows


def native_scope(owner, artifact, subset, spans, source_hash):
    """Conservative full-rate dependency hash for reuse of enhanced observations.

    Initial 4fps equality is insufficient for an 8fps review. Hash all original
    decoded frames, not merely the initial samples. Prior context includes the
    whole previous window conservatively, rather than risk missing its boundary.
    """
    index = scope(subset)
    wanted = {index}
    if any(r.get('requires_previous_boundary') for r in subset.values()):
        wanted.add(index - 1)
    windows = [s for s in spans if s['segment_id'] in wanted]
    if {s['segment_id'] for s in windows} != wanted:
        raise ValueError('scoped review lacks declared prior-window dependency')
    key = stable_hash([VERSION, source_hash, windows])
    path = owner.root / 'media' / 'scope_fingerprints' / (key + '.json')
    with portable_interprocess_lock(path.with_suffix('.lock'), 3600):
        cached = load(path, key)
        if cached is not None:
            return cached
        source = Path(artifact.metadata['local_video_path'])
        before = source.stat()
        streams = probe_media(str(source)).get('streams', [])
        stream = next(s for s in streams if s.get('codec_type') == 'video')
        color = {k: stream.get(k) for k in ('width', 'height', 'pix_fmt', 'color_range',
            'color_space', 'color_transfer', 'color_primaries', 'sample_aspect_ratio')}
        frames = []
        for span in windows:
            start, end = float(span['start_seconds']), float(span['end_seconds'])
            expr = f'select=gte(t\\,{start})*lt(t\\,{end})'
            raw = subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-i', str(source),
                '-map', '0:v:0', '-vf', expr, '-an', '-fps_mode', 'passthrough',
                '-f', 'framemd5', '-'], capture_output=True, check=True, timeout=180).stdout
            if not any(line and not line.startswith(b'#') for line in raw.splitlines()):
                raise ValueError('empty native frame sequence for scoped review')
            frames.append({'window': span, 'decoded_frames_sha256': hashlib.sha256(raw).hexdigest()})
        after = source.stat()
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise ValueError('candidate changed while hashing scoped review evidence')
        value = {'frames': frames, 'color': color}
        save(path, key, value)
        return value


def review(owner, task, artifact, public, subset, rows, folder, group, digest,
           source_hash, schedule, review_uncached):
    """Reuse committed review snapshots before reserving any new review budget."""
    from evovideo_skill.conditioning_verifier import windows
    from evovideo_skill.verifier_review import review_rules, review_components
    rules = review_rules(subset, public)
    components = review_components(rules, rows, owner.profile['disagreement_threshold'])
    if schedule is not None:
        order = {tuple(e['component']): i for i, e in enumerate(schedule)}
        components.sort(key=lambda m: order.get(tuple(m), len(order)))
    audit = {}
    spans = windows(task)
    references = []
    for ref in task.metadata.get('h3_references', []):
        if ref.get('kind') != 'audio':
            references.append({k: v for k, v in ref.items() if k != 'uri'} | {
                'bytes': hashlib.sha256(Path(ref['uri']).read_bytes()).hexdigest()})
    if task.reference_video:
        references.append({'source_video': hashlib.sha256(Path(task.reference_video).read_bytes()).hexdigest()})
    for members in components:
        part = {n: rules[n] for n in members}
        part_rows = {n: deepcopy(rows[n]) for n in members}
        initial_rows = deepcopy(part_rows)
        selection = next((e for e in schedule or [] if e['component'] == members), None)
        if not all(r.get('scoped_measurement_id') for values in part_rows.values() for r in values):
            # Legacy/diagnostic responses without a verified local input identity
            # keep the existing review path; never infer scope from a task name.
            audit.update(review_uncached(part, part_rows))
            rows.update(part_rows)
            continue
        # Include initial judgments in the commit-policy dependency. Strip only
        # their audit provenance, never scores, uncertainty or identity decisions.
        def measured(v):
            if isinstance(v, dict):
                return {k: measured(x) for k, x in v.items() if k not in {
                    'observation_provenance', 'evaluation_reuse', 'audit_file'}}
            if isinstance(v, list):
                return [measured(x) for x in v]
            return v
        native = native_scope(owner, artifact, part, spans, source_hash)
        key = stable_hash([context(owner), public, part, spans, references, native, measured(part_rows)])
        cache = entry_path(owner, 'review', key)
        with portable_interprocess_lock(cache.with_suffix('.lock'), 3600):
            cached = load(cache, key)
            if cached is not None:
                from evovideo_skill.review_snapshot import decision as snapshot_decision
                config = owner.profile['auto_review']
                if cached.get('outcome') == 'terminal_abstention':
                    checked = {'committed': measured(part_rows) == measured(cached['rows'])}
                else:
                    checked = snapshot_decision(part_rows, cached['rows'], policy=config['commit_policy'],
                        required=config['confirmations'], threshold=owner.profile['disagreement_threshold'])
                if set(cached['audit']) != set(members) or not checked['committed']:
                    raise ValueError('scoped review cache no longer satisfies the snapshot contract')
                receipt = {'protocol': VERSION, 'stage': 'review', 'key': key,
                    'origin': cached['origin'], 'cache_entry': str(cache),
                    'current_candidate_hash': source_hash, 'additional_model_calls': 0,
                    'independent_observation': False}
                entries = deepcopy(cached['audit'])
                for n in members:
                    entries[n].update(cache_reuse=receipt, additional_model_calls=0)
                    if schedule is not None:
                        entries[n]['scheduling'] = deepcopy(selection)
                    rows[n] = [reuse_rows({n: r}, receipt)[n] for r in cached['rows'][n]]
                if selection is not None:
                    # This is a read of already acquired evidence, not a newly
                    # scheduled assessment. Do not consume/increase any limit.
                    selection.update(effective_action='reuse_evidence', additional_model_calls=0)
                write_json(folder / f'{group}-{key[:16]}.review-reuse.json', receipt)
                print(f'[conditioning verifier] reused scoped review={scope(part)} key={key[:12]}', flush=True)
                audit.update(entries)
                continue
            # A miss still follows the original schedule and budget. A hit above
            # must not lose valid evidence merely because another candidate's
            # other windows changed its position in the new-review queue.
            entries = review_uncached(part, part_rows)
            audit.update(entries)
            rows.update(part_rows)
            # Seal the first terminal review disposition for identical evidence.
            # This includes abstention: later candidates cannot get a different
            # value merely because their queue position or remaining budget differs.
            # An exception (transport/local failure) never reaches this publication.
            if entries and set(entries) == set(members) and all(
                    e.get('snapshot_commit', {}).get('committed') for e in entries.values()):
                save(cache, key, {'audit': entries, 'rows': part_rows, 'origin': str(folder),
                                 'source_candidate_hash': source_hash})
            elif entries and set(entries) == set(members) and all(
                    e.get('status') == 'abstained' for e in entries.values()):
                if measured(part_rows) != measured(initial_rows):
                    raise ValueError('uncommitted review modified a scoped measurement')
                save(cache, key, {'outcome': 'terminal_abstention', 'audit': entries,
                    'rows': part_rows, 'origin': str(folder), 'source_candidate_hash': source_hash})
    return audit


def summary(folder):
    initial = list(folder.glob('group-*.reuse.json'))
    reviews = list(folder.glob('*.review-reuse.json'))
    return {'protocol': VERSION, 'initial_groups_reused': len(initial),
        'review_components_reused': len(reviews), 'independent_observations_on_hits': 0,
        'qualification': 'Reused evidence is not an independent rating or proof of accuracy. '
            'Actual provider calls remain in calls.jsonl; generation and inherited budgets are unchanged.'}
