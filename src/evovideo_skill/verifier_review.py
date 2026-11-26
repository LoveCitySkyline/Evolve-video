"""Bounded blind evidence acquisition. Unresolved judgments remain abstentions."""
from copy import deepcopy
import json
import math
import os
import tempfile
import subprocess
from pathlib import Path
import time
import uuid
from evovideo_skill.h3_api import portable_interprocess_lock
from evovideo_skill.research_protocol import write_json
from evovideo_skill.research_subgraphs import stable_hash

VERSION = 'bounded-automatic-review-v17.1'
DEFAULTS = dict(enabled=False, max_calls_per_criterion=4, max_calls_per_video=8,
                max_calls_per_run=200, max_seconds_per_video=600, fps=8, max_width=1536,
                secondary_model=None, confirmations=2, policy='all_uncertain',
                min_quality_impact=.02, max_components_per_video=3, commit_policy='resolved_only')
CHECKS = {
    'referents': 'Can all actors/objects NEEDED FOR THIS CLAIM be bound to visible evidence? A task definition alone is not visual identification.',
    'visibility': 'Is the visual evidence sufficient to decide this claim, including a visible counterexample? Not whether the required outcome occurs.',
    'predicate': 'Does the EXACT requirement hold? Decompose explicit clauses without adding requirements.',
    'temporal_scope': 'Does the supplied evidence cover the required time/boundary adequately for this claim? Not whether the event happens at that time.',
}
PREREQUISITE_STATUS = {
    'sufficient': True, 'insufficient': False, 'uncertain': False,
    # Preserve the meaning of saved v27 responses during offline diagnostics.
    'supported': True, 'contradicted': False, 'unknown': False,
}
REVIEW_SYSTEM = '''
This is a bounded evidence review. EACH criterion must contain atomic_checks
with referents, visibility, predicate, temporal_scope. Each object needs evidence.
For referents/visibility/temporal_scope, status is sufficient|insufficient|uncertain.
These are EVIDENCE CONDITIONS, never scores for story success:
- referents: bind necessary people/objects to actual pixels. Being defined in the
  task does not establish that an object is visible or identifiable.
- visibility: sufficient means enough evidence to decide the claim. A clearly
  observed wrong action CAN provide sufficient evidence for a negative verdict.
  An unseen token does NOT prove its location is wrong; an unseen till does NOT
  prove the till is absent. Missing views or unresolved sampling gaps are insufficient.
- temporal_scope: supplied coverage of the correct window/boundary, not occurrence
  of the desired event. A missing action does not make timestamps incorrect.
Only predicate uses supported|contradicted|unknown. It needs a nonempty components
list with source_quote, status and evidence. Quotes must be exact description
substrings, the complete primary proposition, or a complete host-compiled action
requirement from predicate_sources. Cover every listed action requirement.
Predicate is the conjunction of its components. Any failed evidence condition
requires an unknown final judgment (null score), never absent/violated/zero.
A negative predicate requires a visible counterexample, not merely unseen objects.
If all evidence conditions are sufficient, a supported predicate can pass and a
contradicted predicate can fail. Do not label visibility sufficient merely to
justify an existing verdict. Re-evaluate the evidence honestly.
For assessment_patch_only return only requested patches; retain atomic checks.
'''


class ReviewEvidenceConflict(ValueError):
    """Explicit evidential contradictions are abstentions, not formatting retries."""
    nonretryable_evidence_conflict = True

    def __init__(self, issues, format_issues=None):
        self.issues = issues
        self.format_issues = format_issues or []
        super().__init__('review evidence conflict: ' + json.dumps(issues, ensure_ascii=False))


def review_rules(subset, public):
    """Compile quote sources from the immutable story, never from model answers."""
    result = deepcopy(subset)
    rule = result.get('action_alignment_score')
    if rule is None:
        return result
    shots = public.get('metadata', {}).get('story_contract', {}).get('shots', [])
    index = rule.get('story_shot_index')
    requirements = []
    for shot in shots:
        if index is not None and shot['shot_index'] != index:
            continue
        for event in shot.get('events', []):
            quote = event.get('description')
            if isinstance(quote, str) and quote.strip():
                requirements.append({'source': f"shots[{shot['shot_index']}].events.{event['id']}",
                                     'quote': quote})
    rule['review_action_requirements'] = requirements
    return result


def review_components(subset, rows, threshold):
    """Disjoint dependency closures, including currently valid fact consumers."""
    from evovideo_skill.verifier_facts import mark_conflicts, reassessment_closure
    mark_conflicts(rows)
    remaining = {name for name, values in rows.items() if uncertain(values, threshold)}
    components = []
    while remaining:
        seed = min(remaining)
        members = reassessment_closure(subset, {seed})
        components.append(sorted(members))
        remaining -= members
    # Mandatory/shared story facts precede independent generic metrics.
    return sorted(components, key=lambda names: (
        not any(subset[n].get('mandatory') for n in names),
        not any(subset[n].get('fact_contract') for n in names),
        -sum(float(subset[n].get('weight', 1.0)) for n in names
             if uncertain(rows[n], threshold)), names))


def predicate_sources(rule):
    """Only immutable criterion, primary fact and scoped task actions are quote sources."""
    contract = rule.get('fact_contract', {})
    primary = contract.get('facts', {}).get(contract.get('primary_fact'), {})
    return {'description': rule.get('description', ''),
            'primary_proposition': primary.get('proposition'),
            'action_requirements': rule.get('review_action_requirements', [])}


def valid_source_quote(quote, rule):
    sources = predicate_sources(rule)
    return isinstance(quote, str) and bool(quote.strip()) and (
        quote in sources['description'] or quote == sources['primary_proposition']
        or any(quote == item['quote'] for item in sources['action_requirements']))


def add_review_contract(payload):
    """Put the extension in the same required fields the base judge follows."""
    contract = payload['output_contract']
    if contract.get('response_mode') == 'assessment_patch_only':
        return
    check_schema = {'status': 'supported|contradicted|unknown', 'evidence': 'visible support or limitation'}
    schema = {key: {'status': 'sufficient|insufficient|uncertain', 'evidence': CHECKS[key]}
              for key in CHECKS if key != 'predicate'}
    schema['predicate'] = deepcopy(check_schema)
    schema['predicate']['components'] = [{'source_quote': 'exact substring of description OR exact full primary_proposition or action requirement in predicate_sources',
        **deepcopy(check_schema)}]
    for name in payload['criteria']:
        fields = contract.setdefault('fields', {}).setdefault(name, {})
        required = fields.setdefault('required', [])
        if 'atomic_checks' not in required:
            required.append('atomic_checks')
        fields['atomic_checks'] = deepcopy(schema)
        fields['atomic_checks_location'] = f'criteria[{name!r}].atomic_checks (criterion TOP LEVEL, required)'
        shape = contract.get('response_shape', {})
        if isinstance(shape, dict) and isinstance(shape.get('criteria'), dict) and name in shape['criteria']:
            shape['criteria'][name]['atomic_checks'] = deepcopy(schema)
        fields['atomic_checks_instruction'] = ('Assess this whole criterion at the TOP LEVEL. Segment checks cannot '
            'substitute for cross-window continuity, geometry or full-video assessment. Do not copy segment checks upward.')
        contract.setdefault('predicate_sources', {})[name] = predicate_sources(payload['criteria'][name])

class ReviewBudgetExhausted(RuntimeError):
    pass


def options(value=None):
    value = {} if value is None else value
    if not isinstance(value, dict) or set(value) - set(DEFAULTS):
        raise ValueError('unknown auto_review options')
    out = {**DEFAULTS, **value}
    if type(out['enabled']) is not bool:
        raise ValueError('auto_review.enabled must be boolean')
    for key in ('max_calls_per_criterion', 'max_calls_per_video', 'max_calls_per_run',
                'max_seconds_per_video', 'max_width', 'max_components_per_video'):
        if type(out[key]) is not int or out[key] <= 0:
            raise ValueError('invalid auto_review.' + key)
    if type(out['confirmations']) is not int or out['confirmations'] not in (1, 2):
        raise ValueError('auto_review.confirmations must be 1 or 2')
    if out['policy'] not in ('all_uncertain', 'decision_relevant'):
        raise ValueError('invalid auto_review.policy')
    if out['commit_policy'] not in ('resolved_only', 'validated_snapshot'):
        raise ValueError('invalid auto_review.commit_policy')
    if out['commit_policy'] == 'validated_snapshot' and out['confirmations'] != 1:
        raise ValueError('validated_snapshot requires exactly one enhanced assessment')
    if (type(out['min_quality_impact']) not in (int, float)
            or not math.isfinite(out['min_quality_impact']) or not 0 <= out['min_quality_impact'] <= 1):
        raise ValueError('invalid auto_review.min_quality_impact')
    if type(out['fps']) not in (int, float) or not math.isfinite(out['fps']) or not 0 < out['fps'] <= 30:
        raise ValueError('invalid auto_review.fps')
    if out['secondary_model'] is not None and (not isinstance(out['secondary_model'], str) or not out['secondary_model'].strip()):
        raise ValueError('auto_review.secondary_model must be a model ID at the same configured provider')
    return out


def uncertain(rows, threshold):
    from evovideo_skill.verifier_facts import fact_conflicts
    if any(r.get('fact_conflicts') for r in rows) or fact_conflicts({'criterion': rows}):
        return True
    if not rows or any(r.get('status') == 'unobserved' or r.get('scope_issues') for r in rows):
        return True
    if len({r.get('status') for r in rows}) != 1:
        return True
    if rows[0].get('status') == 'not_applicable':
        return False
    if max(r['score'] for r in rows) - min(r['score'] for r in rows) > threshold:
        return True
    segments = {}
    for row in rows:
        for s in row.get('segments', []):
            segments.setdefault(s['segment_id'], []).append(s)
    return any(any(s.get('status') == 'unobserved' for s in ss) or
               len({s['status'] for s in ss}) > 1 or
               (all(s['status'] == 'observed' for s in ss) and
                max(s['score'] for s in ss) - min(s['score'] for s in ss) > threshold)
               for ss in segments.values())


class ReviewLedger:
    """Reserve before sending; crashes cannot reset API budgets on resume."""
    def __init__(self, root, config, candidate, criterion):
        self.path = Path(root) / 'auto_review_budget.json'
        self.config, self.candidate, self.criterion = config, candidate, criterion
        self.criteria = tuple(sorted(criterion)) if isinstance(criterion, (list, tuple)) else (criterion,)

    def reserve(self, ticket=None, *, timeout_seconds=180):
        if type(timeout_seconds) is not int or timeout_seconds <= 0:
            raise ValueError('review request timeout must be a positive integer')
        ticket = ticket or uuid.uuid4().hex
        with portable_interprocess_lock(self.path.with_suffix('.lock'), timeout_seconds=30):
            data = json.loads(self.path.read_text()) if self.path.exists() else {'calls': 0, 'videos': {}}
            video = data['videos'].setdefault(self.candidate, {'calls': 0, 'reserved_seconds': 0, 'criteria': {}})
            if ticket in video.get('reservations', {}):
                raise ValueError('duplicate review reservation')
            count = max(video['criteria'].get(key, 0) for key in self.criteria)
            remaining = self.config['max_seconds_per_video'] - video['reserved_seconds']
            if (data['calls'] >= self.config['max_calls_per_run'] or video['calls'] >= self.config['max_calls_per_video']
                    or count >= self.config['max_calls_per_criterion'] or remaining <= 0):
                raise ReviewBudgetExhausted('automatic review budget exhausted; no score assigned')
            # Follow the selected transport timeout, but never expand the shared
            # per-video budget. Pending/crashed requests retain their reservation.
            timeout = min(timeout_seconds, remaining)
            data['calls'] += 1
            video['calls'] += 1
            for key in self.criteria:
                video['criteria'][key] = video['criteria'].get(key, 0) + 1
            video['reserved_seconds'] += timeout
            video.setdefault('reservations', {})[ticket] = {'seconds': timeout, 'status': 'pending',
                'criterion': list(self.criteria)}
            write_json(self.path, data)
            return timeout

    def settle(self, ticket, elapsed_seconds):
        """Return unused wall-time reservation, never refund a model-call credit.

        A crashed process leaves its full pending reservation charged. Duplicate
        settlement is idempotent and cannot refund other workers' time.
        """
        if not isinstance(elapsed_seconds, (int, float)) or not math.isfinite(elapsed_seconds) or elapsed_seconds < 0:
            raise ValueError('invalid review elapsed time')
        with portable_interprocess_lock(self.path.with_suffix('.lock'), timeout_seconds=30):
            data = json.loads(self.path.read_text())
            video = data['videos'][self.candidate]
            reservation = video.get('reservations', {}).get(ticket)
            if reservation is None or reservation['criterion'] != list(self.criteria):
                raise ValueError('unknown review reservation')
            if reservation['status'] == 'settled':
                return
            # reserved_seconds includes settled actual time plus pending reservations.
            # Charge measured overruns too; subsequent requests then stop.
            video['reserved_seconds'] += elapsed_seconds - reservation['seconds']
            video['spent_seconds'] = video.get('spent_seconds', 0) + elapsed_seconds
            reservation.update(status='settled', actual_seconds=elapsed_seconds)
            write_json(self.path, data)


def _validate_check_row(name, row, rule):
    from evovideo_skill.scoped_judgment import derive_state_assessment

    def conflict(code, message):
        raise ReviewEvidenceConflict([{'criterion': name, 'code': code, 'message': message,
            'status': row.get('status'), 'score': row.get('score'),
            'assessment': deepcopy(row.get('assessment')),
            'atomic_statuses': {key: value.get('status') for key, value in checks.items()}}])

    if not isinstance(row, dict):
        raise ValueError('review judgment must be an object')
    checks = row.pop('atomic_checks', None)
    if not isinstance(checks, dict) or set(checks) != set(CHECKS):
        raise ValueError('review requires all atomic_checks')
    for key, check in checks.items():
        if (not isinstance(check, dict) or check.get('status') not in ({'supported', 'contradicted', 'unknown'} if key == 'predicate' else PREREQUISITE_STATUS)
                or not isinstance(check.get('evidence'), str) or not check['evidence'].strip()):
            raise ValueError('invalid atomic check ' + key)
    components = checks['predicate'].get('components')
    if not isinstance(components, list) or not components:
        raise ValueError('predicate needs source-backed components')
    for part in components:
        if (not isinstance(part, dict) or not valid_source_quote(part.get('source_quote'), rule)
                or part.get('status') not in {'supported', 'contradicted', 'unknown'}
                or not isinstance(part.get('evidence'), str) or not part['evidence'].strip()):
            raise ValueError(f'each component needs an exact criterion quote (description substring or '
                f'complete primary proposition), status and evidence; allowed_sources={predicate_sources(rule)}')
    required_actions = {item['quote'] for item in rule.get('review_action_requirements', [])}
    if required_actions and not required_actions <= {c['source_quote'] for c in components}:
        raise ValueError('action review components must cover every host-compiled action requirement')
    statuses = [c['status'] for c in components]
    predicate = 'contradicted' if 'contradicted' in statuses else 'unknown' if 'unknown' in statuses else 'supported'
    if checks['predicate']['status'] != predicate:
        raise ValueError('predicate contradicts component conjunction')
    observable = all(PREREQUISITE_STATUS[checks[k]['status']] for k in ('referents', 'visibility', 'temporal_scope'))
    conclusion = predicate if observable else 'unknown'
    if row.get('status') == 'unobserved' and row.get('score') is not None:
        conflict('unknown_with_score', 'unobserved judgment must not carry a numeric score')
    derive_state_assessment(row, rule)
    assessment = row.get('assessment', {})
    if not isinstance(assessment, dict):
        raise ValueError('review assessment must be an object')
    outcome = assessment.get('outcome')
    if rule.get('judgment_contract') == 'state-equality-v1':
        if outcome != {'supported': 'satisfied', 'contradicted': 'violated', 'unknown': 'unknown'}[conclusion]:
            conflict('state_evidence_conflict', 'state judgment contradicts atomic checks')
    else:
        unknown = outcome == 'unknown' if rule.get('judgment_contract') else row.get('status') == 'unobserved'
        if unknown != (conclusion == 'unknown'):
            conflict('observability_conflict', 'observability contradicts atomic checks')
        score = row.get('score')
        if conclusion == 'contradicted' and (outcome in {'complete', 'coherent', 'satisfied'} or score == 1):
            conflict('predicate_verdict_conflict', 'violated component cannot receive full credit')
        if conclusion == 'supported' and (outcome in {'absent', 'defective', 'violated'} or score == 0):
            conflict('predicate_verdict_conflict', 'supported components contradict negative judgment')


def validate_checks(raw, criteria):
    """Collect all field-level failures; never invent a replacement visual judgment."""
    clean = deepcopy(raw)
    rows = clean.get('criteria', {}) if isinstance(clean, dict) else {}
    if not isinstance(rows, dict) or set(rows) != set(criteria):
        raise ValueError('review must return exactly the requested criteria')
    evidence_issues, format_issues = [], []
    for name, rule in criteria.items():
        try:
            _validate_check_row(name, rows[name], rule)
        except ReviewEvidenceConflict as exc:
            evidence_issues.extend(exc.issues)
        except (ValueError, KeyError, TypeError) as exc:
            format_issues.append({'criterion': name, 'category': 'response_format', 'error': str(exc)})
    if evidence_issues:
        raise ReviewEvidenceConflict(evidence_issues, format_issues)
    if format_issues:
        raise ValueError(json.dumps(format_issues, ensure_ascii=False))
    return clean


def compress_review_samples(reviewer, evidence, manifest, width_cap):
    """Keep every timestamped sample; JPEG transport leaves PNG anchors intact."""
    view = manifest.get('evaluation_view', {})
    frames = view.get('sampled_frames', [])
    if not frames:
        return evidence, manifest
    source_paths = [reviewer.root / 'media' / frame['media_file'] for frame in frames]
    source_dir = source_paths[0].parent
    expected = [f'{i + 1:06d}.png' for i in range(len(frames))]
    if [p.name for p in source_paths] != expected or any(p.parent != source_dir for p in source_paths):
        raise ValueError('review sample source is not the complete ordered PNG sequence')
    for path, frame in zip(source_paths, frames):
        if stable_hash(path.read_bytes().hex()) != frame['image_hash']:
            raise ValueError('review sample changed before transport encoding')
    encoding = f'jpeg-q2-yuvj444p-v1-w{width_cap}'
    folder = reviewer.root / 'media' / ('review-samples-' + stable_hash([
        [f['image_hash'] for f in frames], encoding]))
    names = [f'{i + 1:06d}.jpg' for i in range(len(frames))]
    if not folder.exists():
        with tempfile.TemporaryDirectory(dir=folder.parent) as tmp:
            target = Path(tmp) / 'frames'
            target.mkdir()
            subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-start_number', '1',
                '-i', str(source_dir / '%06d.png'), '-frames:v', str(len(frames)),
                '-vf', f"scale='min({width_cap},iw)':-2",
                '-fps_mode', 'passthrough', '-c:v', 'mjpeg', '-q:v', '2',
                '-pix_fmt', 'yuvj444p', str(target / '%06d.jpg')],
                check=True, capture_output=True, timeout=120)
            if sorted(p.name for p in target.iterdir()) != names:
                raise ValueError('review JPEG encoding lost sample frames')
            target.replace(folder)
    if sorted(p.name for p in folder.iterdir()) != names:
        raise ValueError('review JPEG cache is incomplete')
    evidence, manifest = list(evidence), deepcopy(manifest)
    replacements = {}
    for frame, name in zip(manifest['evaluation_view']['sampled_frames'], names):
        target = folder / name
        if not target.read_bytes().startswith(b'\xff\xd8\xff'):
            raise ValueError('review sample transport is not JPEG')
        medium = reviewer.media(target, 'image')
        replacements[frame['media_label']] = medium
        frame.update(original_image_hash=frame['image_hash'], original_media_file=frame['media_file'],
            image_hash=medium['source_hash'], media_file=str(target.relative_to(reviewer.root / 'media')),
            transport_encoding=encoding)
    view = manifest['evaluation_view']
    view['sample_transport'] = {'encoding': encoding, 'frame_count': len(frames), 'width_cap': width_cap,
        'qualification': 'Lossy image encoding with an explicit width cap; unchanged timestamps, no dropped samples. '
                         'Original PNG samples retained. Boundary frames, crops and references unchanged.'}
    return [(label, replacements.get(label, medium)) for label, medium in evidence], manifest


def fit_review_samples(reviewer, evidence, manifest):
    """Budget for all media plus JSON overhead; final serialized body is checked too."""
    limit = reviewer.profile['max_request_bytes']
    widths = list(dict.fromkeys(min(reviewer.profile['max_width'], cap)
                               for cap in (reviewer.profile['max_width'], 1152, 768)))
    for width in widths:
        packed, packed_manifest = compress_review_samples(reviewer, evidence, manifest, width)
        total = sum(len(m['data']) for _, m in packed)
        if total <= int(limit * .85):
            break
    view = packed_manifest['evaluation_view']
    view['sample_transport'].update(base64_media_bytes=total, max_request_bytes=limit,
        json_headroom_fraction=.15, final_serialized_size_check=True)
    print(f"[conditioning verifier] review transport samples={len(view['sampled_frames'])} "
          f"width_cap={width} base64_media_bytes={total} request_limit={limit}", flush=True)
    # Even the minimum representation may be too large (e.g. huge references).
    # Preserve the evidence and let the exact request guard abstain, never truncate it.
    return packed, packed_manifest


def add_boundary_crops(reviewer, evidence, manifest):
    """Deterministic overlapping tiles retain the full frame and exact provenance."""
    from evovideo_skill.h3_api import probe_media
    view = manifest.get('evaluation_view', {})
    if view.get('kind') != 'fixed_window_clip':
        return evidence, manifest
    evidence, manifest = reviewer.fixed_window_input(evidence, manifest)
    view = manifest['evaluation_view']
    view['evidence_crops'] = []
    for frame in view.get('boundary_frames', []):
        source = reviewer.root / 'media' / frame['media_file']
        stream = probe_media(str(source))['streams'][0]
        width, height = stream['width'], stream['height']
        cw, ch = max(1, int(width * .6)), max(1, int(height * .6))
        for index, (x, y) in enumerate(((0, 0), (width-cw, 0), (0, height-ch), (width-cw, height-ch))):
            bbox = [x, y, cw, ch]
            digest = stable_hash([frame['image_hash'], bbox, VERSION])
            target = reviewer.root / 'media' / f'review-crop-{digest}.png'
            if not target.exists():
                fd, temporary = tempfile.mkstemp(suffix='.png', dir=target.parent)
                os.close(fd)
                try:
                    subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-y', '-i', str(source),
                        '-vf', f'crop={cw}:{ch}:{x}:{y}', '-frames:v', '1', temporary],
                        check=True, capture_output=True, timeout=30)
                    Path(temporary).replace(target)
                finally:
                    Path(temporary).unlink(missing_ok=True)
            label = (f"CANDIDATE CROP {index}, {frame['boundary']} boundary, segment_id={frame['segment_id']}; "
                f"original-video timestamp={frame['source_timestamp_seconds']}; crop xywh={bbox} "
                f"in supplied boundary frame {width}x{height}; SAME frame, full image also supplied")
            medium = reviewer.media(target, 'image')
            record = {**deepcopy(frame), 'parent_image_hash': frame['image_hash'],
                'image_hash': medium['source_hash'], 'media_file': target.name, 'media_label': label,
                'crop_xywh': bbox, 'parent_dimensions': [width, height],
                'evidence_id': f"s{frame['segment_id']}:{frame['boundary']}:crop{index}"}
            view['evidence_crops'].append(record)
            evidence.append((label, medium))
    return fit_review_samples(reviewer, evidence, manifest)


def review_group(owner, task, artifact, public, subset, rows, folder, group, digest, expected_source_hash=None,
                 schedule=None, _scoped_cache_bypass=False):
    """Configured blind assessments on enhanced evidence, or retain uncertainty."""
    from evovideo_skill.conditioning_verifier import ConditioningVideoVerifier, VerifierFormatError, VerifierEvidenceError
    from evovideo_skill.api_tools import VideoApiError
    config = options(owner.profile.get('auto_review'))
    source_hash = stable_hash(Path(artifact.metadata['local_video_path']).read_bytes().hex())
    if expected_source_hash is not None and source_hash != expected_source_hash:
        raise VerifierEvidenceError('candidate source changed before automatic review')
    from evovideo_skill.scoped_evaluation_cache import enabled as reuse_enabled, review as reuse_review
    if (not _scoped_cache_bypass and reuse_enabled(owner, subset)
            and any(r.get('scoped_measurement_id') for values in rows.values() for r in values)):
        return reuse_review(owner, task, artifact, public, subset, rows, folder, group, digest,
            source_hash, schedule, lambda part, part_rows: review_group(owner, task, artifact,
                public, part, part_rows, folder, group, digest, source_hash, schedule,
                _scoped_cache_bypass=True))
    from evovideo_skill.verifier_facts import fact_conflicts
    subset = review_rules(subset, public)
    audit = {}
    components = review_components(subset, rows, owner.profile['disagreement_threshold'])
    if schedule is not None:
        order = {tuple(e['component']): i for i, e in enumerate(schedule)}
        components.sort(key=lambda members: order.get(tuple(members), len(order)))
    for members in components:
        initial = {name: deepcopy(rows[name]) for name in members}
        if schedule is not None:
            selection = next((e for e in schedule if e['component'] == members), None)
            if selection is None or selection['action'] != 'review':
                for name in members:
                    audit[name] = {'status': 'abstained', 'component': members, 'observations': [],
                        'abstention_kind': 'review_not_scheduled', 'additional_model_calls': 0,
                        'errors': [], 'scheduling': selection,
                        'human_review_required': False}
                continue
        if any(row.get('identity_gate', {}).get('status') == 'blocked'
               for values in initial.values() for row in values):
            for name in members:
                audit[name] = {'status': 'abstained', 'observations': [], 'component': members,
                    'errors': ['shared identity unresolved; no additional review scheduled for this legacy blocked response'],
                    'abstention_kind': 'identity_unresolved', 'human_review_required': False,
                    'review_scope': 'shared_identity', 'additional_model_calls': 0}
            continue
        key = stable_hash([VERSION, group, members, {n: subset[n] for n in members}, config, owner.model, source_hash])[:16]
        root = folder / 'auto_review' / key
        saved = root / 'decision.json'
        if saved.exists():
            decision = json.loads(saved.read_text())
            for name in members:
                audit[name] = decision['criteria'][name]
            if decision['status'] == 'resolved' or decision.get('snapshot_commit', {}).get('committed'):
                rows.update({n: deepcopy(decision['criteria'][n]['observations']) for n in members})
            continue
        root.mkdir(parents=True, exist_ok=True)
        print(f'[conditioning verifier] auto-review component={members} group={group} budgeted=true', flush=True)
        started = time.monotonic()
        results, failures, evidence_issues = [], [], []
        abstention_kind = None
        rule = {name: subset[name] for name in members}
        ledger_root = owner.root.parent if owner.root.name in {'runtime', 'final'} else owner.root
        ledger = ReviewLedger(ledger_root, config, source_hash,
                              [stable_hash([owner.root.name, name, subset[name]]) for name in members])

        class Reviewer(ConditioningVideoVerifier):
            response_contract_instructions = REVIEW_SYSTEM

            def _observe_group(self, path, payload, evidence, operation, subset, spans):
                from evovideo_skill.review_observations import enabled, observe
                if enabled(subset):
                    return observe(self, path, payload, evidence, operation, subset, spans)
                return super()._observe_group(path, payload, evidence, operation, subset, spans)

            def validate_response_contract(self, raw, criteria):
                return validate_checks(raw, criteria)

            def prepare_request_payload(self, payload):
                payload = deepcopy(payload)
                from evovideo_skill.review_observations import VERSION as OBSERVATION_PROTOCOL
                from evovideo_skill.owned_observations import SUPPORTED_VERSIONS
                if payload.get('output_contract', {}).get('response_protocol') not in {OBSERVATION_PROTOCOL, *SUPPORTED_VERSIONS}:
                    add_review_contract(payload)
                    payload['atomic_review'] = {'checks': CHECKS, 'location': 'atomic_checks inside each criterion',
                        'schema': {'evidence_conditions': {'status': 'sufficient|insufficient|uncertain', 'evidence': 'visual identifiability, visibility, or temporal coverage'},
                            'predicate': {'status': 'supported|contradicted|unknown', 'evidence': 'requirement truth'},
                            'predicate.components': [{'source_quote': 'exact description substring, full primary proposition, or complete action requirement from predicate_sources',
                                'status': 'supported|contradicted|unknown', 'evidence': 'support for this clause'}]},
                        'instruction': 'Independently assess ALL explicit requirements including conjunctions. '
                            'Unknown identity or occlusion does not establish a violation. Box-like appearance alone '
                            'does not establish an object function. Never infer identity from the target. '
                            'No new numerical distance, object count or action requirement may be invented. '
                            'Components must cover ALL explicit clauses, including every listed action requirement. '
                            'All criteria in this component must agree on every shared source fact; '
                            'judge each from the supplied evidence without copying expected truth. '
                            'Unknown prerequisites mean unknown judgment. '
                            'Crops supplement the full image; never infer absence outside a crop. '
                            'For physical motion judge physics only, not desired narrative.'}
                return payload

            def request(self, prompt, evidence, operation):
                payload = self.prepare_request_payload(json.loads(prompt))
                # Physical-domain sanitization already happened in _observe_group.
                timeout = getattr(self, 'prepaid_timeout', None)
                if timeout is not None:
                    self.prepaid_timeout = None
                    timeout -= time.monotonic() - self.acquisition_started
                    if timeout < 1:
                        raise ReviewBudgetExhausted('evidence acquisition exhausted reserved review time')
                    ticket = self.prepaid_ticket
                    request_started = self.acquisition_started
                else:
                    ticket = uuid.uuid4().hex
                    timeout = ledger.reserve(ticket, timeout_seconds=self.profile['timeout_seconds'])
                    request_started = time.monotonic()
                self.prepaid_ticket = None
                self.profile['timeout_seconds'] = min(self.profile['timeout_seconds'], max(1, int(timeout)))
                try:
                    raw = super().request(json.dumps(payload, ensure_ascii=False), evidence, operation)
                except Exception:
                    ledger.settle(ticket, time.monotonic() - request_started)
                    raise
                else:
                    ledger.settle(ticket, time.monotonic() - request_started)
                write_json(root / (stable_hash(operation) + '.atomic.raw.json'), raw)
                return raw

        required = config['confirmations']
        review_models = ([config['secondary_model'] or owner.model] if required == 1 else
                         [owner.model, config['secondary_model'] or owner.model])
        for repeat in range(required):
            p = {**owner.profile, 'auto_review': {**config, 'enabled': False}, 'max_attempts': 1,
                 'max_width': max(owner.profile['max_width'], config['max_width']),
                 'fps': max(owner.profile['fps'], config['fps'])}
            p['model'] = review_models[repeat]
            reviewer = Reviewer(p, owner.root)
            reviewer.observation_protocol = owner.observation_protocol
            parsed_cache = root / f'confirmation-{repeat}.parsed.json'
            if parsed_cache.exists():
                cached = json.loads(parsed_cache.read_text())
                results.append(cached)
                if any(uncertain([value], owner.profile['disagreement_threshold']) for value in cached.values()):
                    abstention_kind = 'evidence_unresolved'
                    failures.append('cached valid confirmation contains unresolved evidence; no further confirmation requested')
                    break
                continue
            try:
                ticket = uuid.uuid4().hex
                reviewer.prepaid_timeout = ledger.reserve(ticket, timeout_seconds=p['timeout_seconds'])
                reviewer.prepaid_ticket = ticket
                reviewer.acquisition_started = time.monotonic()
                evidence, manifest = reviewer.evidence(task, artifact)
                if manifest['candidate_hash'] != source_hash:
                    raise VerifierEvidenceError('candidate source changed during automatic review')
                media, manifest = reviewer.group_evidence(evidence, manifest, rule)
                media, manifest = add_boundary_crops(reviewer, media, manifest)
                payload = {'original_task': public, 'criteria': rule, 'evidence_manifest': manifest}
                parsed = reviewer._observe_group(root / f'confirmation-{repeat}.json', payload, media,
                    f'{digest[:12]}/review/{key}/{repeat}', rule, manifest['windows'])
                write_json(parsed_cache, parsed)
                results.append(parsed)
                if any(uncertain([value], owner.profile['disagreement_threshold']) for value in parsed.values()):
                    abstention_kind = 'evidence_unresolved'
                    failures.append('first valid confirmation contains unresolved evidence; no further confirmation requested')
                    break
            except ReviewEvidenceConflict as exc:
                evidence_issues = exc.issues
                abstention_kind = 'evidence_conflict'
                failures.append(str(exc))
                write_json(root / 'evidence-conflict.json', {'issues': exc.issues,
                    'additional_format_issues': exc.format_issues,
                    'policy': 'retain_initial_observations_no_score_no_format_retry'})
                break
            except ReviewBudgetExhausted as exc:
                abstention_kind = 'budget_exhausted'
                failures.append(str(exc))
                break
            except VerifierFormatError as exc:
                abstention_kind = 'invalid_response'
                failures.append(str(exc))
                break
            except (ValueError, VideoApiError) as exc:
                if str(exc).startswith(('verifier media exceeds fixed size budget',
                        'verifier request exceeds fixed byte budget', 'verifier image count exceeds')):
                    abstention_kind = 'request_budget_exceeded'
                    failures.append(str(exc))
                    break
                raise
            finally:
                if getattr(reviewer, 'prepaid_ticket', None) is not None:
                    ledger.settle(reviewer.prepaid_ticket, time.monotonic() - reviewer.acquisition_started)
                    reviewer.prepaid_ticket = None
        confirmations = {name: [result[name] for result in results] for name in members}
        conflicts = fact_conflicts(confirmations)
        unresolved = [name for name, values in confirmations.items()
                      if uncertain(values, owner.profile['disagreement_threshold'])]
        resolved = len(results) == required and not unresolved and not conflicts
        reasons = list(failures)
        if not resolved and abstention_kind is None:
            abstention_kind = 'shared_fact_conflict' if conflicts else 'confirmation_disagreement'
        if len(results) < required and not failures:
            reasons.append(f'fewer than {required} valid review assessments')
        if unresolved:
            reasons.append('component confirmations remain unknown or disputed: ' + ', '.join(unresolved))
        if conflicts:
            reasons.append('shared facts conflict across component confirmations: ' + ', '.join(sorted(conflicts)))
        from evovideo_skill.review_snapshot import decision as snapshot_decision
        snapshot = snapshot_decision(initial, confirmations, policy=config['commit_policy'],
                                     required=required, threshold=owner.profile['disagreement_threshold'])
        entries = {name: {'protocol': VERSION, 'criterion': name, 'component': members,
            'status': 'resolved' if resolved else 'abstained',
            'snapshot_commit': snapshot,
            'initial_observations': initial[name], 'observations': confirmations[name], 'errors': reasons,
            'abstention_kind': abstention_kind, 'evidence_conflicts': evidence_issues,
            'models': review_models[:len(results)],
            'confirmations_required': required, 'confirmation_count': len(results),
            'agreement_checked': len(results) > 1,
            'independent_model': len(set(review_models[:len(results)])) > 1,
            'different_model_from_initial': any(m != owner.model for m in review_models[:len(results)]),
            'review_scope': 'shared_fact_component',
            'qualification': ('Single enhanced-evidence assessment; repeat agreement was not measured. '
                              'This is not independent visual truth.' if required == 1 else
                              'Two blind component reviews; joint consistency is not independent visual truth.')}
            for name in members}
        decision = {'protocol': VERSION, 'component': members, 'criteria': entries,
            'status': 'resolved' if resolved else 'abstained', 'errors': reasons,
            'snapshot_commit': snapshot,
            'shared_fact_conflicts': conflicts, 'abstention_kind': abstention_kind,
            'evidence_conflicts': evidence_issues, 'wall_seconds': time.monotonic() - started}
        # Commit a single whole snapshot. Unknown is not invalid, and is never
        # replaced by a convenient old score or borrowed from another assessment.
        write_json(saved, decision)
        print(f"[conditioning verifier] auto-review component={members} status={decision['status']} "
              f"errors={json.dumps(reasons)} audit={saved}", flush=True)
        audit.update(entries)
        if snapshot['committed']:
            rows.update(deepcopy(confirmations))
    return audit
