import contextlib
import importlib.util
import io
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch


SCRIPT = Path(__file__).resolve().parents[1]/'scripts/resume_conditioning_transport.py'
spec = importlib.util.spec_from_file_location('transport_resume', SCRIPT)
resume = importlib.util.module_from_spec(spec)
spec.loader.exec_module(resume)


def failure(code=504):
    return {'operation': 'job/7/0', 'model': 'fixture', 'error_type': 'HTTPError',
            'http_code': code, 'status': 'failed'}


def evidence(code=504):
    result = resume.AttemptEvidence()
    result.feed('[conditioning verifier] model=fixture job=job/7/0')
    result.feed(resume.DIAGNOSTIC_PREFIX+json.dumps(failure(code)))
    result.feed(resume.STOP_PREFIX)
    return result


def tls_failure(reason='TLS/SSL connection has been closed (EOF) (_ssl.c:992)'):
    detail = {'error_type': 'URLError', 'http_code': None, 'reason': reason}
    return {**failure(), **detail, 'provider_diagnostic': detail}


def tls_evidence(row):
    result = resume.AttemptEvidence()
    result.feed('[conditioning verifier] model=fixture job=job/7/0')
    result.feed(resume.DIAGNOSTIC_PREFIX + json.dumps({
        'operation': row['operation'], 'model': row['model'], **row['provider_diagnostic']}))
    result.feed(resume.STOP_PREFIX)
    return result


class TransportResumeTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.config = self.root/'continuation_config.json'
        for path in (self.config,self.root/'protocol.json',self.root/'checkpoint.json'):
            path.write_text('{"fixture":true}\n')

    def supervise(self, attempts, limit=2):
        with contextlib.redirect_stdout(io.StringIO()), patch.object(resume, 'run_attempt', side_effect=attempts) as run, patch.object(resume.time, 'sleep') as sleep:
            code = resume.supervise(['unused'],self.root,self.root,self.config,{},limit,60)
            return code,run.call_count,[x.args[0] for x in sleep.call_args_list]

    def test_only_new_confirmed_terminal_http_failures_are_retried(self):
        for code in [429,500,502,503,504]:
            self.assertIsNotNone(evidence(code).retry_reason(1,[failure(code)]))
        for code in [400,401,403,404,408,501,None]:
            self.assertIsNone(evidence(code).retry_reason(1,[failure(code)]))
        self.assertIsNone(evidence().retry_reason(1,[]))
        self.assertIsNone(evidence().retry_reason(1,[{**failure(),'status':'complete'}]))
        self.assertIsNone(evidence().retry_reason(1,[{**failure(),'operation':'other'}]))
        self.assertIsNone(evidence().retry_reason(2,[failure()]))
        self.assertIsNone(evidence().retry_reason(0,[failure()]))

    def test_new_request_budget_exit_and_traceback_clear_retry_permission(self):
        for line in ['[conditioning verifier] model=fixture job=other',
                     '[conditioning] budget_censored: limit',
                     'Traceback (most recent call last):']:
            e = evidence()
            e.feed(line)
            self.assertIsNone(e.retry_reason(1,[failure()]))
        e = resume.AttemptEvidence()
        e.feed(resume.DIAGNOSTIC_PREFIX+'not-json')
        e.feed(resume.STOP_PREFIX)
        self.assertIsNone(e.retry_reason(1,[failure()]))

    def test_tls_eof_requires_matching_new_persisted_failure(self):
        for reason in ['TLS/SSL connection has been closed (EOF) (_ssl.c:992)',
                       '[SSL: UNEXPECTED_EOF_WHILE_READING] EOF occurred in violation of protocol (_ssl.c:1006)']:
            row = tls_failure(reason)
            e = tls_evidence(row)
            self.assertEqual(e.retry_reason(1, [row])['kind'], 'tls_eof')
            self.assertIsNone(e.retry_reason(1, []))
            for changed in [{'provider_diagnostic': {}}, {'status': 'complete'},
                            {'operation': 'other'}, {'model': 'other'},
                            {'provider_diagnostic': tls_failure('other')['provider_diagnostic']}]:
                self.assertIsNone(e.retry_reason(1, [{**row, **changed}]))
            for code in [0, 2, 130]:
                self.assertIsNone(e.retry_reason(code, [row]))
            e.feed('[conditioning verifier] model=fixture job=next')
            self.assertIsNone(e.retry_reason(1, [row]))

    def test_other_url_and_ssl_errors_are_not_retried(self):
        for reason in ['[SSL: CERTIFICATE_VERIFY_FAILED] certificate verify failed',
                       'hostname mismatch', 'Name or service not known', 'unknown url type',
                       'EOF', 'TLS handshake failed', None,
                       'certificate invalid; TLS/SSL connection has been closed (EOF)']:
            row = tls_failure(reason)
            self.assertIsNone(tls_evidence(row).retry_reason(1, [row]))
        for line in ['[conditioning] budget_censored: limit', 'Traceback (most recent call last):']:
            row = tls_failure()
            e = tls_evidence(row)
            e.feed(line)
            self.assertIsNone(e.retry_reason(1, [row]))

    def test_tls_resume_count_and_backoff_are_bounded(self):
        row = tls_failure()
        reason = tls_evidence(row).retry_reason(1, [row])
        self.assertEqual(self.supervise([(1, reason)]*3), (1, 3, [60, 120]))
        self.assertEqual(self.supervise([(1, reason)], limit=0), (1, 1, []))

    def test_resume_count_and_backoff_are_bounded(self):
        self.assertEqual(self.supervise([(1,failure())]*3),(1,3,[60,120]))
        self.assertEqual(self.supervise([(1,failure())],limit=0),(1,1,[]))
        self.assertEqual(self.supervise([(1,failure()),(0,None)]),(0,2,[60]))

    def test_nontransport_failure_or_interrupt_never_restarts(self):
        for attempts, expected in [([(1,None)],1), ([(2,None)],2),
                                   ([(0,None)],0), ([KeyboardInterrupt()],130)]:
            self.assertEqual(self.supervise(attempts),(expected,1,[]))

    def test_configuration_change_during_wait_stops_before_relaunch(self):
        def change(_):
            self.config.write_text('{"changed":true}')
        with contextlib.redirect_stdout(io.StringIO()), patch.object(resume,'run_attempt',return_value=(1,failure())) as run, patch.object(resume.time,'sleep',side_effect=change):
            self.assertEqual(resume.supervise([],self.root,self.root,self.config,{},2,60),1)
            self.assertEqual(run.call_count,1)

    def test_log_reader_excludes_historical_or_truncated_logs(self):
        path = self.root/'verifier/runtime/calls.jsonl'
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps(failure())+'\n')
        offsets = resume.call_offsets(self.root)
        self.assertEqual(resume.new_last_calls(offsets),[])
        with path.open('a') as handle:
            handle.write(json.dumps(failure())+'\n')
        self.assertEqual(resume.new_last_calls(offsets),[failure()])
        path.write_text('')
        self.assertEqual(resume.new_last_calls(offsets),[])

    def test_subprocess_outage_then_success_preserves_inputs_and_checkpoint(self):
        self.check_subprocess_outage(failure())

    def test_subprocess_tls_eof_then_success_preserves_inputs_and_checkpoint(self):
        self.check_subprocess_outage(tls_failure())

    def check_subprocess_outage(self, failure_row):
        original = {p:p.read_bytes() for p in [self.config,self.root/'protocol.json',self.root/'checkpoint.json']}
        program = '''
import json,sys
from pathlib import Path
root=Path(sys.argv[1]); marker=root/'launched'
if marker.exists():
    print('completed fixture')
    sys.exit(0)
marker.write_text('1')
row=json.loads(sys.argv[2])
path=root/'verifier/runtime/calls.jsonl'; path.parent.mkdir(parents=True)
path.write_text(json.dumps(row)+'\\n')
print('[conditioning verifier] model=fixture job=job/7/0')
print('[verifier HTTP diagnostic] '+json.dumps(row))
print('[conditioning] stopped: verifier unavailable; no valid quality observation')
sys.exit(1)
'''
        with contextlib.redirect_stdout(io.StringIO()), patch.object(resume.time,'sleep'):
            code = resume.supervise([sys.executable,'-c',program,str(self.root),json.dumps(failure_row)],self.root,
                                    SCRIPT.parent.parent,self.config,os.environ.copy(),2,60)
        self.assertEqual(code,0)
        self.assertTrue((self.root/'launched').exists())
        for p,value in original.items():
            self.assertEqual(p.read_bytes(),value)
        rows = [json.loads(x) for x in (self.root/'transport_resumes.jsonl').read_text().splitlines()]
        self.assertEqual([r['returncode'] for r in rows if r['status']=='finished'],[1,0])


if __name__ == '__main__':
    unittest.main()
