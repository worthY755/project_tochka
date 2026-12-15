"""Synthetic protocol tests; fake human attestations below are test fixtures only."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from test_alexandra_judge import CARD, RESPONSE, reply, FakeJudge as OriginalFake
from nir_eval.judge_agent import evaluate_run, calibrate, resume_run, resume_plan
from nir_eval.judge_agent.calibration import prepare_labels, prepare_policy, require_admission
from nir_eval.judge_agent.runs import load_run, write, sha, read
from nir_eval.business.providers import BudgetedJudge, JudgeUnavailable, JudgeReply, DisabledJudge
from nir_eval.business.schema import ValidationError

class FakeJudge(OriginalFake):
    def judge(self,messages,case_id):
        self.calls.append(messages);value=next(self.replies)
        if isinstance(value,BaseException):raise value
        return JudgeReply(value)


CONFIG={'type':'openai-compatible','base_url':'http://127.0.0.1:9/v1','model':'fixture-only','max_calls':10,'structured_retries':0}
POLICY={'id':'unit-test-policy','approved_by':'FIXTURE NOT REAL APPROVAL','min_examples':3,
    'min_critical_examples':1,'min_negative_examples':2,'min_coverage':1,'min_pass_agreement':1,
    'min_critical_recall':1,'max_false_pass_rate':0,'max_score_mae':0,
    'required_categories':['good','bad','critical']}


def labels(source='independent-human'):
    rows=[]
    for id_,score,critical in [('good',4,False),('bad',0,False),('critical',4,True)]:
        rows.append({'id':id_,'card':copy.deepcopy(CARD),'candidate':RESPONSE['response']+' fixture '+id_,'category':id_,
            'expected':{'criteria':{'request':score},'critical_errors':{'invented':critical}},
            'annotation':{'source':source,'reviewer':'TEST FIXTURE reviewer, not real human data','confirmed':True}})
    return rows


def factory(fake):
    def make(config,**kwargs):
        if config is None or config.get('type')=='disabled':return DisabledJudge()
        return BudgetedJudge(fake,config.get('max_calls',100),config.get('structured_retries',0))
    return patch('nir_eval.judge_agent.agent.make_judge',side_effect=make)


class DurableJudgeTests(unittest.TestCase):
    def setUp(self):self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name)
    def tearDown(self):self.tmp.cleanup()
    def responses(self):
        return [dict(RESPONSE,configuration='answer'+str(i)) for i in range(3)]
    def calibration(self,answers=None,source='independent-human',policy=None,folder='cal'):
        fake=FakeJudge(answers or [reply(),reply(0),reply(critical=True)])
        with factory(fake):result=calibrate(labels(source),policy or POLICY,CONFIG,self.root/folder)
        return result,fake
    def interrupt(self):
        fake=FakeJudge([reply(),KeyboardInterrupt()])
        with factory(fake),self.assertRaises(KeyboardInterrupt):
            evaluate_run(CARD,self.responses(),CONFIG,self.root/'source',uncalibrated=True)
        return fake
    def test_duplicate_calibration_input_cannot_inflate_sample_size(self):
        data=labels();data[1]['candidate']=data[0]['candidate']
        with self.assertRaises(ValidationError):calibrate(data,POLICY,CONFIG,self.root/'duplicate')
    def test_rubric_without_critical_errors_supports_explicit_not_applicable_recall(self):
        data=labels()[:2]
        for item in data:
            item['card']['rubric']['critical_errors']=[];item['expected']['critical_errors']={}
        p={**POLICY,'min_examples':2,'min_negative_examples':1,'min_critical_examples':0,'min_critical_recall':None,'required_categories':['good','bad']}
        replies=[]
        for score in [4,0]:
            value=json.loads(reply(score));value['critical_errors']=[];replies.append(json.dumps(value))
        with factory(FakeJudge(replies)):result=calibrate(data,p,CONFIG,self.root/'no-critical')
        self.assertEqual(result['status'],'accepted');self.assertIsNone(result['metrics']['critical_recall'])
    def test_lowlevel_api_labels_unadmitted_results(self):
        from nir_eval.judge_agent import JudgeAgent
        with factory(FakeJudge([reply()])):
            row=JudgeAgent(CONFIG).assess_card(CARD,RESPONSE['response'])
        self.assertEqual(row['model_admission']['status'],'diagnostic_not_admitted')
    def test_changed_implementation_invalidates_admission(self):
        self.calibration()
        with patch('nir_eval.judge_agent.runs.implementation',return_value='changed-code'):
            with self.assertRaises(ValidationError):require_admission(self.root/'cal',CONFIG,CARD)
    def test_changed_selection_policy_cannot_hide_duplicate_judge_input(self):
        data=labels();data[1]['candidate']=data[0]['candidate']
        data[1]['card']['policy']['max_mean_cost_usd']=.01
        with self.assertRaises(ValidationError):calibrate(data,POLICY,CONFIG,self.root/'duplicate-policy')
    def test_default_model_evaluation_blocked_without_admission(self):
        with patch('nir_eval.judge_agent.runs.execute') as provider:
            # Input validator constructs only a disabled judge; no actual API factory.
            with self.assertRaises((ValidationError,ValueError)):
                evaluate_run(CARD,[RESPONSE],CONFIG,self.root/'out')
        self.assertFalse((self.root/'out').exists())
    def test_diagnostic_result_explicitly_not_admitted(self):
        with factory(FakeJudge([reply()])):
            evaluate_run(CARD,[RESPONSE],CONFIG,self.root/'out',uncalibrated=True)
        row=next(iter(load_run(self.root/'out')['records'].values()))
        self.assertEqual(row['model_admission']['status'],'diagnostic_not_admitted')
    def test_acceptance_metrics_and_binding(self):
        result,_=self.calibration();self.assertEqual(result['status'],'accepted')
        self.assertEqual(result['metrics']['critical_recall'],1)
        auth=require_admission(self.root/'cal',CONFIG,CARD);self.assertEqual(auth['status'],'accepted')
    def test_synthetic_labels_never_admit_model(self):
        result,_=self.calibration(source='synthetic-control');self.assertEqual(result['status'],'control_only')
        with self.assertRaises(ValidationError):require_admission(self.root/'cal',CONFIG,CARD)
    def test_false_pass_rejects_model(self):
        result,_=self.calibration([reply(),reply(),reply(critical=True)])
        self.assertEqual(result['status'],'rejected');self.assertEqual(result['metrics']['false_pass_rate'],.5)
    def test_unknown_critical_label_counts_as_missed_detection(self):
        result,_=self.calibration([reply(),reply(0),JudgeUnavailable('judge_connection_unavailable')])
        self.assertEqual(result['status'],'rejected');self.assertEqual(result['metrics']['unknown'],1)
        self.assertEqual(result['metrics']['critical_recall'],0)
    def test_unconfirmed_human_labels_not_accepted(self):
        data=labels();data[0]['annotation']['confirmed']=False
        with factory(FakeJudge([reply(),reply(0),reply(critical=True)])):
            result=calibrate(data,POLICY,CONFIG,self.root/'unconfirmed')
        self.assertEqual(result['status'],'control_only')
    def test_no_default_acceptance_thresholds(self):
        with self.assertRaises(ValidationError):calibrate(labels(),prepare_policy(),CONFIG,self.root/'bad-policy')
        self.assertFalse((self.root/'bad-policy').exists())
    def test_blank_label_template_cannot_be_used_as_ground_truth(self):
        template=prepare_labels(CARD,[RESPONSE])
        self.assertIsNone(template[0]['expected']['criteria']['request'])
        with self.assertRaises(ValidationError):calibrate(template,POLICY,CONFIG,self.root/'bad-labels')
    def test_admission_tampering_rejected(self):
        self.calibration();p=self.root/'cal/admission.json';data=read(p);data['metrics']['coverage']=0;write(p,data)
        with self.assertRaises(ValidationError):require_admission(self.root/'cal',CONFIG,CARD)
    def test_different_model_configuration_rejected(self):
        self.calibration()
        with self.assertRaises(ValidationError):require_admission(self.root/'cal',dict(CONFIG,model='other'),CARD)
    def test_changed_rubric_scope_rejected(self):
        self.calibration();card=copy.deepcopy(CARD);card['rubric']['criteria'][0]['description']='Different criterion'
        with self.assertRaises(ValidationError):require_admission(self.root/'cal',CONFIG,card)
    def test_accepted_run_is_required_by_public_api(self):
        self.calibration()
        with factory(FakeJudge([reply()])):
            evaluate_run(CARD,[RESPONSE],CONFIG,self.root/'production',admission_run=self.root/'cal')
        row=next(iter(load_run(self.root/'production')['records'].values()))
        self.assertEqual(row['model_admission']['status'],'accepted')
    def test_resume_reuses_completed_without_repeating_calls(self):
        self.interrupt();snapshot={p.name:p.read_bytes() for p in (self.root/'source').iterdir() if p.is_file()}
        plan=resume_plan(self.root/'source');self.assertEqual(plan['completed'],1);self.assertEqual(plan['pending'],2)
        self.assertEqual(plan['started_calls_total'],2);self.assertEqual(len(plan['uncertain_job_ids']),1)
        fake=FakeJudge([reply(),reply()])
        with factory(fake):m=resume_run(self.root/'source',self.root/'resumed',retry_uncertain=True)
        self.assertEqual(m['reused_jobs'],1);self.assertEqual(len(fake.calls),2)
        state=load_run(self.root/'resumed');self.assertEqual(state['started_total'],4)
        self.assertEqual(snapshot,{p.name:p.read_bytes() for p in (self.root/'source').iterdir() if p.is_file()})
    def test_uncertain_retry_needs_explicit_authorization(self):
        self.interrupt()
        with self.assertRaises(ValidationError):resume_run(self.root/'source',self.root/'blocked')
        self.assertFalse((self.root/'blocked').exists())
    def test_budget_not_reset_on_resume(self):
        fake=FakeJudge([reply()])
        with factory(fake):m=evaluate_run(CARD,self.responses(),dict(CONFIG,max_calls=1),self.root/'budget',uncalibrated=True)
        self.assertEqual(m['state'],'interrupted');self.assertEqual(m['completed_jobs'],1)
        fresh=FakeJudge([reply(),reply()])
        with factory(fresh):m=resume_run(self.root/'budget',self.root/'no-more-budget')
        self.assertEqual(len(fresh.calls),0);self.assertEqual(m['state'],'interrupted')
        with factory(fresh):m=resume_run(self.root/'no-more-budget',self.root/'extended',additional_calls=2)
        self.assertEqual(m['state'],'complete');self.assertEqual(load_run(self.root/'extended')['started_total'],3)
    def test_completed_failures_are_not_implicitly_retried(self):
        with factory(FakeJudge([JudgeUnavailable('judge_connection_unavailable')])):
            evaluate_run(CARD,[RESPONSE],CONFIG,self.root/'failed',uncalibrated=True)
        fresh=FakeJudge([])
        with factory(fresh):m=resume_run(self.root/'failed',self.root/'preserved')
        self.assertEqual(len(fresh.calls),0);self.assertEqual(m['reused_jobs'],1)
        with factory(FakeJudge([reply()])):m=resume_run(self.root/'failed',self.root/'retried',retry_failed=True)
        self.assertEqual(m['new_started_calls'],1)
    def test_truncated_last_record_recovered_conservatively(self):
        self.interrupt()
        with (self.root/'source/records.jsonl').open('ab') as stream:stream.write(b'{"partial":')
        self.assertTrue(resume_plan(self.root/'source')['tail_ignored'])
        with factory(FakeJudge([reply(),reply()])):
            self.assertEqual(resume_run(self.root/'source',self.root/'fixed',retry_uncertain=True)['state'],'complete')
    def test_changed_input_snapshot_rejected_before_resume(self):
        self.interrupt();p=self.root/'source/jobs.json';p.write_text('[]')
        with self.assertRaises(ValidationError):resume_plan(self.root/'source')
    def test_completed_record_corruption_rejected(self):
        with factory(FakeJudge([reply()])):evaluate_run(CARD,[RESPONSE],CONFIG,self.root/'done',uncalibrated=True)
        with (self.root/'done/records.jsonl').open('a') as stream:stream.write('{}\n')
        with self.assertRaises(ValidationError):resume_plan(self.root/'done')
    def test_resume_budget_lineage_tampering_rejected(self):
        self.interrupt()
        with factory(FakeJudge([reply(),reply()])):resume_run(self.root/'source',self.root/'resumed',retry_uncertain=True)
        p=self.root/'resumed/manifest.json';data=read(p);data['inherited_started_calls']=0;write(p,data)
        with self.assertRaises(ValidationError):resume_plan(self.root/'resumed')
    def test_calibration_resume_recomputes_admission(self):
        fake=FakeJudge([reply(),KeyboardInterrupt()])
        with factory(fake),self.assertRaises(KeyboardInterrupt):calibrate(labels(),POLICY,CONFIG,self.root/'partial-cal')
        with factory(FakeJudge([reply(0),reply(critical=True)])):
            resume_run(self.root/'partial-cal',self.root/'resumed-cal',retry_uncertain=True)
        self.assertEqual(read(self.root/'resumed-cal/admission.json')['status'],'accepted')
    def test_new_resume_output_cannot_be_inside_source(self):
        self.interrupt()
        with self.assertRaises(ValidationError):resume_run(self.root/'source',self.root/'source/nested',retry_uncertain=True)


# Real localhost HTTP transport with artificial completions: no actual LLM.
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import threading
from contextlib import contextmanager, redirect_stdout
import io


@contextmanager
def http_fixture(fail_first=False):
    seen=[]
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args):pass
        def do_POST(self):
            value=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            seen.append(value)
            if fail_first and len(seen)==1:
                self.send_response(503);self.end_headers();self.wfile.write(b'{}');return
            payload=json.loads(value['messages'][-1]['content']);candidate=payload['candidate']
            text=reply(0 if candidate.endswith('fixture bad') else 4,critical=candidate.endswith('fixture critical'))
            body=json.dumps({'choices':[{'message':{'content':text},'finish_reason':'stop'}],
                'usage':{'prompt_tokens':10,'completion_tokens':10,'total_tokens':20}}).encode()
            self.send_response(200);self.send_header('Content-Type','application/json');self.send_header('Content-Length',str(len(body)));self.end_headers();self.wfile.write(body)
    server=ThreadingHTTPServer(('127.0.0.1',0),Handler)
    thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
    try:yield dict(CONFIG,base_url=f'http://127.0.0.1:{server.server_port}/v1'),seen
    finally:server.shutdown();server.server_close();thread.join()


class HTTPAndCLITests(unittest.TestCase):
    def test_real_transport_calibration_then_gated_evaluation(self):
        with tempfile.TemporaryDirectory() as folder,http_fixture() as (config,seen):
            root=Path(folder)
            result=calibrate(labels(),POLICY,config,root/'cal')
            self.assertEqual(result['status'],'accepted')
            m=evaluate_run(CARD,[RESPONSE],config,root/'evaluation',admission_run=root/'cal')
            self.assertEqual(m['new_started_calls'],1);self.assertEqual(len(seen),4)
            sent=json.dumps(seen)
            self.assertNotIn('FIXTURE NOT REAL APPROVAL',sent)
            self.assertNotIn('TEST FIXTURE reviewer',sent)
    def test_http_failure_preserved_and_only_explicitly_retried(self):
        with tempfile.TemporaryDirectory() as folder,http_fixture(fail_first=True) as (config,seen):
            root=Path(folder)
            evaluate_run(CARD,[RESPONSE],config,root/'source',uncalibrated=True)
            state=load_run(root/'source');self.assertEqual(next(iter(state['records'].values()))['judge']['status'],'unavailable')
            resume_run(root/'source',root/'preserved');self.assertEqual(len(seen),1)
            resume_run(root/'source',root/'retried',retry_failed=True)
            self.assertEqual(len(seen),2);self.assertEqual(load_run(root/'retried')['started_total'],2)
    def test_cli_prepares_blank_templates_and_does_not_run_them(self):
        from nir_eval.judge_agent.__main__ import main
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);write(root/'card.json',CARD);(root/'responses.jsonl').write_text(json.dumps(RESPONSE)+'\n')
            self.assertEqual(main(['prepare-labels','--card',str(root/'card.json'),'--responses',str(root/'responses.jsonl'),'--output',str(root/'templates')]),0)
            self.assertEqual(main(['calibrate','--labels',str(root/'templates/labels.template.jsonl'),
                '--acceptance-policy',str(root/'templates/acceptance-policy.template.json'),
                '--output',str(root/'not-created')]),2)
            self.assertFalse((root/'not-created').exists())

if __name__=='__main__':unittest.main()
