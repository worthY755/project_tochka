"""Synthetic offline helpers. Numbers below are fixtures, never benchmark evidence."""
from contextlib import contextmanager,redirect_stdout
import io
from pathlib import Path
import shutil
from unittest.mock import patch
import importlib.util

from nir_eval.agents.common import copy_json,read,write
from nir_eval.agents.runner.card_adapter import load_export
from nir_eval.business.schema import canonical,digest
from nir_eval.process_analyst.schema import solver_case
from nir_eval.providers import Generation

HAS_GRAPH=importlib.util.find_spec('langgraph') is not None
EXAMPLE=Path(__file__).resolve().parents[1]/'examples/agents_demo/export'


def export_to(root,change=None):
    root=Path(root);shutil.copytree(EXAMPLE,root)
    card=read(root/'task_card.json')
    if change:change(card)
    for name,value in [('task_card.json',card),('cases.jsonl',solver_case(card)),('rubrics.jsonl',card['rubric']),('policy.json',card['policy']),
                       ('confirmation.json',{'card_sha256':digest(card),'confirmed_at_utc':'2026-12-15T00:00:00+00:00','calls':[]})]:write(root/name,value)
    return load_export(root)


def plan(techniques=None):
    api={'type':'openai-compatible','base_url':'http://127.0.0.1:9/v1'}
    return {'solvers':[{'provider':dict(api),'model':'fixture-solver','parameters':{'temperature':0.1,'max_tokens':128},
                       'techniques':techniques or ['direct','cot','few-shot'],'max_calls':3,'repetitions':1,
                       'few_shot':{'input':'Попросите каталог.','output':'Подскажите, пожалуйста, доступен ли каталог.'}}],
            'judge':{'type':'generation-provider','provider':dict(api),'model':'fixture-judge','parameters':{'temperature':0,'max_tokens':256},
                     'max_calls':3,'structured_retries':0}}


class CannedMatrix:
    def __init__(self,export):self.export=export;self.jobs=[];self.concurrency=[]
    def __call__(self,jobs,max_concurrency,on_result,*,on_started=None):
        self.concurrency.append(max_concurrency)
        for job in jobs:
            self.jobs.append(copy_json(job))
            if on_started:on_started(job['job_id'],'2026-12-15T00:00:00+00:00')
            if job['context']['config']=='business-judge':
                # Same fixed response quality for all configurations: a tie, no arbitrary winner.
                text=canonical({'case_id':self.export.case['id'],
                  'criteria':[{'id':c['id'],'score':4,'rationale':'Synthetic fixture.','evidence':[]} for c in self.export.rubric['criteria']],
                  'critical_errors':[{'id':c['id'],'detected':False,'rationale':'Synthetic fixture.','evidence':[]} for c in self.export.rubric['critical_errors']]})
            else:text='Синтетический ответ без выдуманного срока.'
            on_result(job['job_id'],Generation(text,{'prompt_tokens':10,'completion_tokens':5},{'cost_usd':0.01}),0.02)
        return {'scheduler':'offline-canned-fixture','completed':len(jobs)}


@contextmanager
def offline_engine(export):
    fixture=CannedMatrix(export)
    # Any accidental real request fails the test, even to localhost.
    with patch('socket.create_connection',side_effect=AssertionError('Network forbidden')),\
         patch('urllib.request.OpenerDirector.open',side_effect=AssertionError('HTTP forbidden')),\
         patch('nir_eval.business.running.evaluate_jobs',side_effect=fixture),redirect_stdout(io.StringIO()):
        yield fixture
