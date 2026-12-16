"""Explicit SYNTHETIC evidence for selector tests; never benchmark/model results.

Contractual provenance fields below exist to exercise the strict core loader.
Every experiment/run additionally carries a mandatory synthetic evidence label.
The new agent rejects these files unless allow_synthetic=True is explicit.
No solver or judge model is called, and all metric values are handwritten.
"""
from pathlib import Path
import hashlib
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from nir_eval.business.schema import canonical, digest
from nir_eval.business.evaluation import parse_judgement
from nir_eval.business.running import load_solver_config, load_judge_config

KIND = 'synthetic-fixture-not-model-results'
POLICY = {'min_mean_judge_score': .8, 'min_judge_coverage': 1, 'min_judge_pass_rate': .5,
    'max_generation_error_rate': 0, 'max_judge_critical_error_rate': 0, 'min_tasks': 2,
    'objective': 'quality', 'max_mean_solver_latency_seconds': 5,
    'max_mean_total_latency_seconds': None, 'max_mean_cost_usd': .02}


def write(path, value):
    Path(path).write_text(canonical(value)+'\n',encoding='utf-8')


def jsonl(path, rows):
    Path(path).write_text(''.join(canonical(x)+'\n' for x in rows),encoding='utf-8')


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def make_fixture(root, *, mode='selected'):
    root = Path(root);root.mkdir(parents=True,exist_ok=False)
    inputs = root/'inputs';inputs.mkdir()
    cases = [{'id':f'case{i}', 'task':'Напишите вежливую просьбу сообщить дату доставки.',
              'context':'Дата доставки пока неизвестна.', 'rubric_id':'r'} for i in [1,2]]
    rubric = {'id':'r','criteria':[{'id':'request','description':'Есть просьба сообщить дату.','weight':1},
                                 {'id':'tone','description':'Вежливый тон.','weight':1}],
              'critical_errors':[], 'pass_threshold':.8}
    jsonl(inputs/'cases.jsonl',cases);jsonl(inputs/'rubrics.jsonl',[rubric])
    provider = {'type':'openai-compatible','base_url':'http://127.0.0.1:9/v1','timeout_seconds':1}
    write(inputs/'judge.json',{'type':'generation-provider','provider':provider,'model':'fixture-judge-not-real','max_calls':10})
    config_names = ['solver-a.json','solver-b.json']
    write(inputs/'experiment.json',{'schema_version':1,'solvers':config_names,'judge':'judge.json','policy':POLICY})
    for index,name in enumerate(config_names):
        model = ['fixture-expensive','fixture-balanced'][index]
        scores = [4,4] if index==0 and mode not in {'tie','none'} else [4,3]
        solver = {'provider':provider,'model':model,'configurations':[{'name':'measured','instruction':'Пишите вежливо.',
                    'parameters':{'temperature':0,'max_tokens':128}}],'repetitions':1,'max_calls':10}
        write(inputs/name,solver)
        folder = root/Path(name).stem;folder.mkdir()
        responses=[];generations=[];evaluations=[]
        for case in cases:
            key={'id':case['id'],'model':model,'configuration':'measured','repetition':0}
            answer='Здравствуйте! Сообщите дату доставки. Спасибо!'
            messages=[{'role':'user','content':case['task']+' '+case['context']}]
            responses.append({**key,'provenance':'model-inference','status':'ok','response':answer})
            generations.append({**key,'provenance':'model-inference','error':None,'messages':messages,
                'prompt_sha256':digest(messages),'raw_output':answer,'latency_seconds':6 if index==0 else 1,
                'latency_scope':'synthetic fixed call scope'})
            criteria=[{'id':k,'score':score,'rationale':'Synthetic fixture grade, not an LLM judgement.',
                       'evidence':[]} for k,score in zip(['request','tone'],scores)]
            parsed=parse_judgement(canonical({'case_id':case['id'],'criteria':criteria,'critical_errors':[]}),case,rubric,answer)
            row={**key,'schema_version':'business-judge-v1','checks_role':'diagnostic_only',
                'response_provenance':'model-inference','response_status':'ok','candidate_sha256':digest(answer),
                'case_sha256':digest(case),'rubric_id':'r','rubric_sha256':digest(rubric),
                'status':'passed' if parsed['passed'] else 'failed','score':parsed['score'],'passed':parsed['passed'],
                'judge':{'status':'evaluated','model':'fixture-judge-not-real','provenance':'model-inference',
                         **parsed,'latency_seconds':2},'total_cost_usd':.04 if index==0 else .01}
            if mode=='unknown' and index==0:
                row['judge'].update(status='unavailable',score=None,passed=None)
                row.update(score=None,passed=None,status='not_evaluated')
            evaluations.append(row)
        manifest={'schema_version':'business-pipeline-v1','state':'completed','target_quality_method':'neural_judge_only',
            'evidence_kind':KIND,'cases_sha256':sha(inputs/'cases.jsonl'),'rubrics_sha256':sha(inputs/'rubrics.jsonl'),
            'solver_config_sha256':digest(load_solver_config(inputs/name)),
            'judge_config_sha256':digest(load_judge_config(inputs/'judge.json')),'solver_model':model,
            'judge_type':'generation-provider','case_ids':[c['id'] for c in cases], 'configuration_names':['measured'],
            'repetitions':1,'planned_attempts':2,'solver_completed_attempts':2,'evaluated_attempts':2,
            'judge_evaluated':sum(r['judge']['status']=='evaluated' for r in evaluations),
            'judge_latency_scope':'synthetic judge call scope','total_latency_scope':'solver_plus_judge_call_seconds',
            'cost_measurement':{'currency':'USD','scope':'solver_plus_judge_per_attempt','basis':'provider_reported'}}
        for filename, rows, key in [('responses.jsonl',responses,'responses_sha256'),('solver_records.jsonl',generations,'solver_records_sha256'),('records.jsonl',evaluations,'records_sha256')]:
            jsonl(folder/filename,rows);manifest[key]=sha(folder/filename)
        write(folder/'manifest.json',manifest)
    inputs_list=['experiment.json','cases.jsonl','rubrics.jsonl','judge.json',*config_names]
    write(root/'experiment-manifest.json',{'state':'completed','evidence_kind':KIND,
        'planned_runs':['solver-a','solver-b'],'runs':['solver-a','solver-b'],
        'input_hashes':{name:sha(inputs/name) for name in inputs_list}})
    return root


if __name__ == '__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',required=True)
    args=p.parse_args();make_fixture(args.output)
    print('Synthetic files written; zero model calls. Not model-quality evidence.')
