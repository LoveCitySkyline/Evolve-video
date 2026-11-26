"""Bounded recovery from verifier HTTP outages and TLS EOF; no protocol edits."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid


TRANSIENT_HTTP = {429, 500, 502, 503, 504}
DIAGNOSTIC_PREFIX = '[verifier HTTP diagnostic] '
STOP_PREFIX = '[conditioning] stopped: verifier unavailable; no valid quality observation'


def transient_kind(diagnostic):
    code = diagnostic.get('http_code')
    if diagnostic.get('error_type') == 'HTTPError':
        return 'http' if type(code) is int and code in TRANSIENT_HTTP else None
    if diagnostic.get('error_type') != 'URLError' or code is not None:
        return None
    reason = diagnostic.get('reason')
    if not isinstance(reason, str):
        return None
    reason = reason.lower()
    # Only recognized premature TLS closure, not arbitrary URL/SSL errors
    # (certificate verification, configuration and DNS failures stay terminal).
    if any(word in reason for word in ('certificate', 'verify_failed', 'hostname')):
        return None
    if ('tls/ssl connection has been closed (eof)' in reason or
            ('ssl' in reason and 'eof occurred in violation of protocol' in reason)):
        return 'tls_eof'
    return None


class AttemptEvidence:
    def __init__(self):
        self.diagnostic = None
        self.stopped = False
        self.fatal = False

    def feed(self, line):
        if line.startswith('[conditioning verifier] model='):
            self.diagnostic = None
            self.stopped = False
        if line.startswith(DIAGNOSTIC_PREFIX):
            try:
                value = json.loads(line[len(DIAGNOSTIC_PREFIX):])
                self.diagnostic = value if isinstance(value, dict) else None
            except (ValueError, TypeError):
                self.diagnostic = None
        if line.startswith(STOP_PREFIX):
            self.stopped = True
        if line.startswith(('Traceback (most recent call last)', '[conditioning] budget_censored:')):
            self.fatal = True

    def retry_reason(self, returncode, new_last_calls):
        d = self.diagnostic or {}
        code = d.get('http_code')
        kind = transient_kind(d)
        if (returncode != 1 or not self.stopped or self.fatal or
                kind is None or not d.get('operation') or not d.get('model')):
            return None
        # A printed line alone is not enough: require a newly appended terminal
        # request failure. Old calls.jsonl / incomplete.json never trigger retries.
        for row in new_last_calls:
            if (row.get('status') == 'failed' and row.get('http_code') == code and
                    row.get('error_type') == d.get('error_type') and
                    row.get('operation') == d['operation'] and row.get('model') == d.get('model')):
                if kind == 'tls_eof':
                    detail = row.get('provider_diagnostic')
                    if (not isinstance(detail, dict) or transient_kind(detail) != kind or
                            detail.get('reason') != d.get('reason')):
                        continue
                return {'kind': kind, 'http_code': code, 'operation': d['operation']}
        return None


def call_offsets(root):
    return {p: (p.stat().st_ino, p.stat().st_size) if p.exists() else (None, 0)
            for p in (root/'verifier/runtime/calls.jsonl', root/'verifier/final/calls.jsonl')}


def new_last_calls(offsets):
    rows = []
    for path, (inode, offset) in offsets.items():
        if not path.exists():
            continue
        stat = path.stat()
        if (inode is not None and inode != stat.st_ino) or stat.st_size < offset:
            continue  # Replaced/truncated logs are not trustworthy retry evidence.
        last = None
        with path.open('rb') as handle:
            handle.seek(offset)
            for line in handle:
                try:
                    value = json.loads(line)
                    last = value if isinstance(value, dict) else None
                except (ValueError, UnicodeError):
                    last = None
        if last is not None:
            rows.append(last)
    return rows


def snapshot(root, config):
    return {str(path): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (root/'protocol.json', config)}


def supervise(command, run_dir, cwd, config, env, max_resumes, delay_seconds):
    original = snapshot(run_dir, config)
    session = uuid.uuid4().hex
    def audit(value):
        with (run_dir/'transport_resumes.jsonl').open('a') as handle:
            handle.write(json.dumps({'session': session, **value}, ensure_ascii=False)+'\n')
    for attempt in range(max_resumes + 1):
        if snapshot(run_dir, config) != original:
            audit({'status': 'configuration_changed', 'attempt': attempt})
            print('[transport resume] config/protocol changed; stopped without launching', flush=True)
            return 1
        print(f'[transport resume] launch={attempt+1}/{max_resumes+1}; same directory and budget', flush=True)
        audit({'status': 'started', 'attempt': attempt})
        try:
            # The runner resolves relative task paths from the repository root.
            # Pass its run directory separately to read only that run's call log.
            returncode, reason = run_attempt(command, cwd, run_dir, env)
        except KeyboardInterrupt:
            audit({'status': 'interrupted', 'attempt': attempt})
            print('\n[transport resume] interrupted; no automatic restart', flush=True)
            return 130
        except OSError as exc:
            audit({'status': 'launch_error', 'attempt': attempt, 'error_type': type(exc).__name__})
            print(f'[transport resume] launch failed: {type(exc).__name__}', flush=True)
            return 1
        retry = reason is not None and attempt < max_resumes
        audit({'status': 'finished', 'attempt': attempt, 'returncode': returncode,
               'transport_failure': reason, 'will_resume': retry})
        if not retry:
            if reason is not None:
                print('[transport resume] automatic resume limit reached; checkpoint retained', flush=True)
            return returncode if returncode >= 0 else 128 - returncode
        delay = min(delay_seconds * (2 ** attempt), 300)
        label = 'TLS EOF' if reason.get('kind') == 'tls_eof' else f'HTTP {reason["http_code"]}'
        print(f'[transport resume] {label}; wait {delay}s, then resume cached work', flush=True)
        try:
            time.sleep(delay)
        except KeyboardInterrupt:
            audit({'status': 'interrupted_during_wait', 'attempt': attempt})
            return 130


def run_attempt(command, cwd, run_dir, env):
    # Keep subprocess cwd and persisted-log root distinct.
    offsets = call_offsets(run_dir)
    evidence = AttemptEvidence()
    process = subprocess.Popen(command, cwd=cwd, env=env, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, text=True, encoding='utf-8',
                               errors='replace', bufsize=1)
    try:
        for line in process.stdout:
            print(line, end='', flush=True)
            evidence.feed(line)
        returncode = process.wait()
    finally:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        process.stdout.close()
    return returncode, evidence.retry_reason(returncode, new_last_calls(offsets))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--config', type=Path, help='Default: RUN_DIR/continuation_config.json')
    parser.add_argument('--max-resumes', type=int, default=2, choices=range(4),
                        help='At most this many additional launches per invocation (default 2)')
    parser.add_argument('--delay-seconds', type=int, default=60)
    args = parser.parse_args()
    if not 0 <= args.delay_seconds <= 300:
        parser.error('--delay-seconds must be between 0 and 300')
    run_dir = args.run_dir.resolve()
    config = (args.config or run_dir/'continuation_config.json').resolve()
    for path in (config, run_dir/'checkpoint.json', run_dir/'protocol.json'):
        if not path.is_file():
            parser.error(f'required file not found: {path}')
    repo = Path(__file__).resolve().parents[1]
    command = [sys.executable, '-u', '-m', 'evovideo_skill.conditioning_runner',
               '--config', str(config), '--output-dir', str(run_dir), '--phase', 'learn', '--continue']
    protocol = json.loads((run_dir/'protocol.json').read_text())
    if ((run_dir/'learning_import.json').exists() and
            'codex_exec' in protocol.get('signature', {}).get('planner', {})):
        command.append('--restore-import-model')
    env = os.environ.copy()
    env['PYTHONPATH'] = str(repo/'src') + (os.pathsep + env['PYTHONPATH'] if env.get('PYTHONPATH') else '')
    from evovideo_skill.h3_api import portable_interprocess_lock
    with portable_interprocess_lock(run_dir/'.transport_resume.lock', timeout_seconds=1):
        result = supervise(command, run_dir, repo, config, env, args.max_resumes, args.delay_seconds)
    raise SystemExit(result)


if __name__ == '__main__':
    main()
