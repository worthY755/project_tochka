"""Durable judge-only runs. Resume writes a new directory and keeps the budget."""
from __future__ import annotations
from datetime import datetime, timezone
import hashlib
import os
from pathlib import Path
import shutil

from .agent import JudgeAgent, task_card_inputs, detached
from ..business.providers import validate_config
from ..business.schema import ValidationError, canonical, digest, fields, identifier, string, strict_json
from ..business.evaluation import parse_judgement

RUN_VERSION = 'alexandra-judge-run-v2'


def now(): return datetime.now(timezone.utc).isoformat()
def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path): return strict_json(Path(path).read_text(encoding='utf-8'))


def implementation():
    own = Path(__file__).parent
    core = own.parent/'business'
    paths = [*sorted(own.glob('*.py')), core/'evaluation.py', core/'providers.py', core/'schema.py', own.parent/'providers.py', own.parent/'native_backend.py', own.parent/'api_support.py']
    return digest({str(p.relative_to(own.parent)):sha(p) for p in paths})


def write(path, data):
    path = Path(path);tmp = path.with_suffix(path.suffix+'.tmp')
    with tmp.open('w',encoding='utf-8') as stream:
        stream.write(canonical(data)+'\n');stream.flush();os.fsync(stream.fileno())
    tmp.replace(path)


def append(path, row):
    with Path(path).open('a',encoding='utf-8') as stream:
        stream.write(canonical(row)+'\n');stream.flush();os.fsync(stream.fileno())


def jobs_for_responses(card, responses):
    # Eager validation, with no inference. Model identity remains outside prompts.
    JudgeAgent().assess_responses(card, responses)
    return [{'id':'answer-'+digest([r['id'],r['model'],r['configuration'],r.get('repetition',0)])[:24],
             'card':detached(card),'candidate':r.get('response',''),'response_status':r.get('status','ok'),
             'identity':{k:r[k] for k in ['model','configuration']}
                        | {'repetition':r.get('repetition',0),'response_provenance':r.get('provenance','user-supplied-unverified')}}
            for r in responses]


def validate_jobs(jobs):
    if not isinstance(jobs,list) or not 1 <= len(jobs) <= 10000:
        raise ValidationError('Expected 1–10000 jobs')
    seen=set()
    for job in jobs:
        fields(job,('id','card','candidate','response_status'),('identity',))
        identifier(job['id']);task_card_inputs(job['card']);string(job['candidate'],nonempty=False)
        if job['id'] in seen: raise ValidationError('Duplicate job ID')
        if job['response_status'] not in ['ok','error','missing']:raise ValidationError('Invalid response status')
        if 'identity' in job:
            fields(job['identity'],('model','configuration','repetition','response_provenance'))
            string(job['identity']['model'],200);identifier(job['identity']['configuration'])
            if type(job['identity']['repetition']) is not int or job['identity']['repetition']<0:raise ValidationError('Invalid repetition')
            string(job['identity']['response_provenance'],200)
        seen.add(job['id'])


def lines(path, strict):
    data=Path(path).read_bytes();parts=data.splitlines(keepends=True);rows=[];tail=False
    for i,line in enumerate(parts):
        if not line.endswith(b'\n'):
            if strict or i!=len(parts)-1:raise ValidationError('Truncated completed journal')
            tail=True;break
        if line.strip():rows.append(strict_json(line.decode('utf-8')))
    return rows,tail


def verify_record(row, job, config_hash, code_hash):
    if not isinstance(row,dict):raise ValidationError('Invalid saved record')
    proof=row.get('record_sha256');payload={k:v for k,v in row.items() if k!='record_sha256'}
    if proof!=digest(payload) or row.get('job_sha256')!=digest(job) or row.get('config_sha256')!=config_hash or row.get('implementation_sha256')!=code_hash:
        raise ValidationError('Saved record fingerprint mismatch')
    case,rubric=task_card_inputs(job['card'])
    if (row.get('id')!=case['id'] or row.get('case_sha256')!=digest(case)
        or row.get('rubric_sha256')!=digest(rubric) or row.get('task_card_sha256')!=digest(job['card'])
        or row.get('response_status')!=job['response_status']
        or row.get('candidate_sha256')!=(digest(job['candidate']) if job['response_status']=='ok' else None)):
        raise ValidationError('Saved record differs from input')
    if any(row.get(k)!=v for k,v in job.get('identity',{}).items()):raise ValidationError('Saved response identity changed')
    judge=row.get('judge',{})
    if judge.get('status')=='evaluated':
        parsed=parse_judgement(canonical({'case_id':case['id'],'criteria':judge.get('criteria'),
            'critical_errors':judge.get('critical_errors')}),case,rubric,job['candidate'])
        if any(row.get(k)!=parsed[k] or judge.get(k)!=parsed[k] for k in ['score','passed']):
            raise ValidationError('Saved judgement aggregate mismatch')
    elif judge.get('status') not in ['unavailable','error','not_evaluated'] or any(obj.get(k) is not None for obj in [row,judge] for k in ['score','passed']):
        raise ValidationError('Invalid unknown judgement')


def load_run(source):
    root=Path(source).resolve();m=read(root/'manifest.json')
    if not isinstance(m,dict) or m.get('schema_version')!=RUN_VERSION or m.get('state') not in ['running','interrupted','complete']:
        raise ValidationError('Resume requires a v2 judge run')
    for filename in ['jobs.json','judge-config.json','context.json']:
        if m.get('inputs',{}).get(filename)!=sha(root/filename):raise ValidationError('Run input hash mismatch')
    jobs=read(root/'jobs.json');validate_jobs(jobs);config=read(root/'judge-config.json');validate_config(config)
    context=read(root/'context.json');code_hash=m.get('implementation_sha256')
    if code_hash!=implementation():raise ValidationError('Judge implementation changed; use the original version for resume')
    if m.get('planned_jobs')!=len(jobs):raise ValidationError('Saved job plan count mismatch')
    strict=m['state']=='complete'
    for filename in ['records.jsonl','events.jsonl']:
        if strict and m.get('artifacts',{}).get(filename)!=sha(root/filename):raise ValidationError('Completed run hash mismatch')
    saved,tail=lines(root/'records.jsonl',strict);events,event_tail=lines(root/'events.jsonl',strict)
    job_map={j['id']:j for j in jobs};records={};previous=None;started=[]
    for event in events:
        payload={k:v for k,v in event.items() if k!='event_sha256'}
        if event.get('previous_sha256')!=previous or event.get('event_sha256')!=digest(payload) or event.get('job_id') not in job_map:
            raise ValidationError('Broken event journal')
        previous=event['event_sha256']
        if event.get('kind')=='call_started':started.append(event['job_id'])
        elif event.get('kind') not in ['call_finished','call_error']:raise ValidationError('Unknown event type')
    for row in saved:
        key=row.get('job_id')
        if key not in job_map or key in records:raise ValidationError('Unknown or duplicate saved job')
        verify_record(row,job_map[key],digest(config),code_hash);records[key]=row
    inherited=m.get('inherited_started_calls',0)
    if type(inherited) is not int or inherited<0:raise ValidationError('Invalid inherited call count')
    extra=m.get('additional_calls_authorized',0)
    if type(extra) is not int or extra<0:raise ValidationError('Invalid explicit budget extension')
    if 'resume' in m:
        history=root/'history'
        if sha(history/'manifest.json')!=m['resume']['source_manifest_sha256']:raise ValidationError('Resume history changed')
        old=read(history/'manifest.json');old_events,_=lines(history/'events.jsonl',False)
        expected_inherited=old['inherited_started_calls']+sum(x.get('kind')=='call_started' for x in old_events)
        if inherited!=expected_inherited or m.get('call_budget')!=old['call_budget']+extra:
            raise ValidationError('Resume budget lineage mismatch')
    elif inherited or m.get('call_budget')!=(config.get('max_calls',100) if config['type']!='disabled' else 0):
        raise ValidationError('Initial budget differs from configuration')
    total=inherited+len(started)
    limit=m.get('call_budget')
    if type(limit) is not int or limit<total:raise ValidationError('Invalid saved budget')
    pending=[j['id'] for j in jobs if j['id'] not in records]
    uncertain=set(started)-set(records)
    if tail or event_tail:uncertain.update(pending)
    if strict and (pending or m.get('completed_jobs')!=len(records)):raise ValidationError('Completed run has missing records')
    return {'root':root,'manifest':m,'jobs':jobs,'config':config,'context':context,'records':records,
            'pending':pending,'uncertain':sorted(uncertain),'started_total':total,'tail_ignored':tail or event_tail}


def resume_plan(source, *, retry_failed=False):
    state=load_run(source);records=state['records']
    retry=[key for key,row in records.items() if retry_failed and row['judge']['status'] in ['error','unavailable']]
    return {'completed':len(records),'pending':len(state['pending']),'uncertain_job_ids':state['uncertain'],
            'retry_failed_job_ids':retry,'started_calls_total':state['started_total'],
            'remaining_calls':state['manifest']['call_budget']-state['started_total'],
            'tail_ignored':state['tail_ignored'],'warning':'Uncertain requests may already have incurred cost; retry requires explicit authorization.'}


def execute(jobs, config, output, *, context, allow_remote=False, source=None,
            retry_uncertain=False, retry_failed=False, additional_calls=0):
    jobs=detached(jobs);validate_jobs(jobs);config=detached(config or {'type':'disabled'});validate_config(config)
    if type(additional_calls) is not int or additional_calls<0:raise ValidationError('Invalid added call budget')
    code_hash=implementation();prior=None;reused={};inherited=0
    budget=config.get('max_calls',100) if config['type']!='disabled' else 0
    output=Path(output).resolve()
    if source is not None:
        prior=load_run(source)
        if output==prior['root'] or output.is_relative_to(prior['root']):raise ValidationError('Resume must use a new directory outside the source')
        if digest(jobs)!=digest(prior['jobs']) or digest(config)!=digest(prior['config']) or digest(context)!=digest(prior['context']):
            raise ValidationError('Resume inputs/configuration changed')
        if prior['uncertain'] and not retry_uncertain:raise ValidationError('Use --retry-uncertain after reviewing the resume plan')
        reused={k:v for k,v in prior['records'].items() if not (retry_failed and v['judge']['status'] in ['error','unavailable'])}
        inherited=prior['started_total'];budget=prior['manifest']['call_budget']
    elif additional_calls:raise ValidationError('Additional calls are only supported on explicit resume')
    budget+=additional_calls
    # No transport calls are made by construction; all input checks precede output.
    agent=JudgeAgent(config,allow_remote=allow_remote)
    if agent._judge.kind!='disabled':agent._judge.remaining=budget-inherited
    output.mkdir(parents=True,exist_ok=False)
    for filename,value in [('jobs.json',jobs),('judge-config.json',config),('context.json',context)]:write(output/filename,value)
    for filename in ['records.jsonl','events.jsonl']:(output/filename).touch()
    m={'schema_version':RUN_VERSION,'state':'running','created_at_utc':now(),'implementation_sha256':code_hash,
       'inputs':{f:sha(output/f) for f in ['jobs.json','judge-config.json','context.json']},'planned_jobs':len(jobs),
       'completed_jobs':0,'call_budget':budget,'inherited_started_calls':inherited,'new_started_calls':0,
       'additional_calls_authorized':additional_calls,'reused_jobs':len(reused)}
    if prior:
        history=output/'history';history.mkdir()
        for name in ['manifest.json','records.jsonl','events.jsonl']:shutil.copyfile(prior['root']/name,history/name)
        m['resume']={'source_manifest_sha256':sha(prior['root']/'manifest.json'),'retry_uncertain_authorized':retry_uncertain,
                     'retry_failed_authorized':retry_failed,'truncated_tail_ignored':prior['tail_ignored']}
    def save():
        m['artifacts']={name:sha(output/name) for name in ['records.jsonl','events.jsonl']}
        write(output/'manifest.json',m)
    previous=None;current=None
    def event(kind, **kwargs):
        nonlocal previous
        e={'kind':kind,'job_id':current,'at_utc':now(),'previous_sha256':previous,**kwargs}
        e['event_sha256']=digest(e);append(output/'events.jsonl',e);previous=e['event_sha256']
    if agent._judge.kind!='disabled':
        actual=agent._judge.provider
        class Tracked:
            kind=actual.kind;model=actual.model
            def judge(self,messages,case_id):
                event('call_started',prompt_sha256=digest(messages));m['new_started_calls']+=1;save()
                try:
                    result=actual.judge(messages,case_id)
                except BaseException:
                    # Even a caught transport failure may have reached the API.
                    event('call_error');raise
                event('call_finished',output_sha256=digest(result.text))
                return result
        agent._judge.provider=Tracked()
    save()
    try:
        for job in jobs:
            current=job['id']
            if current in reused:
                row=detached(reused[current]);row.pop('record_sha256');row['reused_from_manifest_sha256']=m['resume']['source_manifest_sha256']
            else:
                if job['response_status']=='ok' and agent._judge.kind!='disabled' and agent._judge.remaining<=0:
                    m.update(state='interrupted',reason_code='call_budget_exhausted');break
                row=agent.assess_card(job['card'],job['candidate'],response_status=job['response_status'])
                row.update(job.get('identity',{}))
                row.update(job_id=current,job_sha256=digest(job),config_sha256=digest(config),implementation_sha256=code_hash,
                           model_admission=context.get('authorization',{'status':'not_applicable'}))
            row['record_sha256']=digest(row);append(output/'records.jsonl',row);m['completed_jobs']+=1;save()
        else:m['state']='complete'
    except BaseException as exc:
        m.update(state='interrupted',failure_type=type(exc).__name__);save();raise
    m['finished_at_utc']=now();save()
    return m


def evaluate_run(card, responses, config, output, *, admission_run=None, uncalibrated=False, allow_remote=False):
    from .calibration import require_admission
    config=detached(config or {'type':'disabled'});jobs=jobs_for_responses(card,responses)
    authorization={'status':'not_configured'}
    if config.get('type')!='disabled':
        if admission_run and uncalibrated:raise ValidationError('Choose admission or diagnostics')
        if admission_run:authorization=require_admission(admission_run,config,card)
        elif uncalibrated:authorization={'status':'diagnostic_not_admitted'}
        else:raise ValidationError('Judge has no admission: provide --admission-run or explicit --uncalibrated diagnostics')
    return execute(jobs,config,output,context={'mode':'evaluation','authorization':authorization},allow_remote=allow_remote)


def resume_run(source, output, *, retry_uncertain=False, retry_failed=False, additional_calls=0, allow_remote=False):
    state=load_run(source)
    result=execute(state['jobs'],state['config'],output,context=state['context'],source=source,
        retry_uncertain=retry_uncertain,retry_failed=retry_failed,additional_calls=additional_calls,allow_remote=allow_remote)
    if state['context'].get('mode')=='calibration':
        from .calibration import finalize
        finalize(output)
    return result
