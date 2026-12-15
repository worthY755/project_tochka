"""Human-labelled calibration and a reproducible, scope-bound admission gate."""
from pathlib import Path

from .agent import task_card_inputs, detached
from .runs import execute, load_run, implementation, sha, read, write
from ..business.schema import ValidationError, fields, identifier, string, number, digest

POLICY_FIELDS=('id','approved_by','min_examples','min_critical_examples','min_negative_examples',
    'min_coverage','min_pass_agreement','min_critical_recall','max_false_pass_rate','max_score_mae','required_categories')


def scope(card):
    return digest({'process':card['process'],'rubric':card['rubric'],'schema_version':card['schema_version']})


def validate_policy(policy):
    fields(policy,POLICY_FIELDS);identifier(policy['id']);string(policy['approved_by'],200)
    for key in ['min_examples','min_negative_examples']:
        if type(policy[key]) is not int or policy[key]<1:raise ValidationError('Calibration counts must be explicitly positive')
    if type(policy['min_critical_examples']) is not int or policy['min_critical_examples']<0:raise ValidationError('Invalid critical example count')
    if policy['min_critical_recall'] is not None:number(policy['min_critical_recall'],0,1)
    for key in ['min_coverage','min_pass_agreement','max_false_pass_rate','max_score_mae']:
        number(policy[key],0,1)
    categories=policy['required_categories']
    if not isinstance(categories,list) or not categories or any(not isinstance(x,str) or not x.strip() for x in categories) or len(set(categories))!=len(categories):
        raise ValidationError('Explicit unique calibration categories required')


def validate_labels(labels):
    if not isinstance(labels,list) or not labels or len(labels)>10000:raise ValidationError('Expected labelled examples')
    seen=set();inputs_seen=set()
    for label in labels:
        fields(label,('id','card','candidate','expected','annotation','category'))
        identifier(label['id']);string(label['candidate'],nonempty=False);string(label['category'],200)
        if label['id'] in seen:raise ValidationError('Duplicate calibration label')
        seen.add(label['id']);case,rubric=task_card_inputs(label['card'])
        input_key=digest([case,rubric,label['candidate']])
        if input_key in inputs_seen:raise ValidationError('Duplicate calibration input; adjudicate duplicate annotations before running')
        inputs_seen.add(input_key)
        fields(label['expected'],('criteria','critical_errors'))
        for name,expected_ids in [('criteria',[x['id'] for x in rubric['criteria']]),
                                  ('critical_errors',[x['id'] for x in rubric['critical_errors']])]:
            value=label['expected'][name]
            if not isinstance(value,dict) or set(value)!=set(expected_ids):raise ValidationError('Human labels must cover the full rubric')
            for grade in value.values():
                if name=='criteria':
                    if type(grade) is not int or not 0<=grade<=4:raise ValidationError('Human criterion grades must be integers 0–4')
                elif type(grade) is not bool:raise ValidationError('Human critical labels must be boolean')
        a=label['annotation'];fields(a,('source','reviewer','confirmed'))
        if a['source'] not in ['independent-human','synthetic-control'] or type(a['confirmed']) is not bool:
            raise ValidationError('Explicit annotation provenance required')
        string(a['reviewer'],200)


def jobs_for_labels(labels):
    validate_labels(labels)
    return [{'id':x['id'],'card':detached(x['card']),'candidate':x['candidate'],'response_status':'ok'} for x in labels]


def expected(label):
    rubric=label['card']['rubric'];grades=label['expected']['criteria'];critical=label['expected']['critical_errors']
    score=sum(grades[c['id']]*c['weight'] for c in rubric['criteria'])/(4*sum(c['weight'] for c in rubric['criteria']))
    return score,score>=rubric['pass_threshold'] and not any(critical.values())


def summarize(labels, policy, records, config_hash, code_hash, *, completed):
    validate_labels(labels);validate_policy(policy)
    if len({scope(x['card']) for x in labels})!=1:
        raise ValidationError('One calibration must cover one process/rubric scope')
    has_critical=bool(labels[0]['card']['rubric']['critical_errors'])
    if has_critical and (policy['min_critical_examples']<1 or policy['min_critical_recall'] is None):
        raise ValidationError('Critical-error rubric requires a recall target and positive critical examples')
    if not has_critical and (policy['min_critical_examples']!=0 or policy['min_critical_recall'] is not None):
        raise ValidationError('No critical-error types: explicitly set min_critical_examples=0 and min_critical_recall=null')
    known=[];agreements=[];errors=[];critical_hits=0;critical_total=0;false_pass=0;negative=0;critical_examples=0
    for label in labels:
        truth_score,truth_pass=expected(label);negative+=not truth_pass
        targets=label['expected']['critical_errors'];critical_total+=sum(targets.values());critical_examples+=any(targets.values())
        row=records.get(label['id']);evaluated=row is not None and row['judge']['status']=='evaluated'
        if not evaluated:continue
        known.append(row);agreements.append(row['passed']==truth_pass);false_pass+=(not truth_pass and row['passed'])
        actual={x['id']:x['score'] for x in row['judge']['criteria']}
        errors.extend(abs(actual[key]-value)/4 for key,value in label['expected']['criteria'].items())
        detected={x['id']:x['detected'] for x in row['judge']['critical_errors']}
        critical_hits+=sum(value and detected[key] for key,value in targets.items())
    metrics={'examples':len(labels),'evaluated':len(known),'unknown':len(labels)-len(known),
        'coverage':len(known)/len(labels),'pass_agreement':sum(agreements)/len(agreements) if agreements else None,
        'critical_recall':critical_hits/critical_total if critical_total else None,
        'false_pass_rate':false_pass/negative if negative else None,
        'score_mae':sum(errors)/len(errors) if errors else None,
        'critical_examples':critical_examples,'negative_examples':negative}
    reasons=[]
    for metric,threshold in [('examples','min_examples'),('critical_examples','min_critical_examples'),('negative_examples','min_negative_examples'),
                              ('coverage','min_coverage'),('pass_agreement','min_pass_agreement'),('critical_recall','min_critical_recall')]:
        if policy[threshold] is not None and (metrics[metric] is None or metrics[metric]<policy[threshold]):reasons.append(metric+'_below_requirement')
    for metric,threshold in [('false_pass_rate','max_false_pass_rate'),('score_mae','max_score_mae')]:
        if metrics[metric] is None or metrics[metric]>policy[threshold]:reasons.append(metric+'_above_requirement_or_unknown')
    missing=set(policy['required_categories'])-{x['category'] for x in labels}
    if missing:reasons.append('required_categories_missing')
    independent=all(x['annotation']['source']=='independent-human' and x['annotation']['confirmed'] for x in labels)
    if not completed:status='incomplete';reasons.append('run_incomplete')
    elif not independent:status='control_only';reasons.append('independent_confirmed_human_labels_required')
    else:status='rejected' if reasons else 'accepted'
    result={'schema_version':'judge-admission-v1','status':status,'metrics':metrics,'reasons':reasons,
        'policy_sha256':digest(policy),'labels_sha256':digest(labels),'config_sha256':config_hash,
        'implementation_sha256':code_hash,'scope_sha256':scope(labels[0]['card']),
        'limitation':'Scope-bound sample acceptance under explicit thresholds; annotation provenance is a human attestation, not a digital signature or general accuracy guarantee.'}
    result['admission_sha256']=digest(result)
    return result


def finalize(run):
    state=load_run(run);ctx=state['context']
    if ctx.get('mode')!='calibration':raise ValidationError('Expected a calibration run')
    labels=ctx['labels'];policy=ctx['acceptance_policy']
    if digest(jobs_for_labels(labels))!=digest(state['jobs']):raise ValidationError('Calibration jobs differ from labels')
    summary=summarize(labels,policy,state['records'],digest(state['config']),state['manifest']['implementation_sha256'],completed=state['manifest']['state']=='complete')
    write(Path(run)/'admission.json',summary)
    return summary


def calibrate(labels, acceptance_policy, config, output, *, allow_remote=False):
    jobs=jobs_for_labels(labels);validate_policy(acceptance_policy)
    # Validate scope/acceptance rules before any transport call.
    summarize(labels,acceptance_policy,{},digest(config),implementation(),completed=False)
    context={'mode':'calibration','labels':labels,'acceptance_policy':acceptance_policy,
             'authorization':{'status':'calibration_only'}}
    execute(jobs,config,output,context=context,allow_remote=allow_remote)
    return finalize(output)


def require_admission(run, config, card):
    state=load_run(run)
    if state['context'].get('mode')!='calibration' or state['manifest']['state']!='complete':
        raise ValidationError('A completed calibration is required')
    labels=state['context']['labels'];policy=state['context']['acceptance_policy']
    if digest(jobs_for_labels(labels))!=digest(state['jobs']):raise ValidationError('Calibration jobs differ from labels')
    recomputed=summarize(labels,policy,state['records'],digest(state['config']),state['manifest']['implementation_sha256'],completed=True)
    if read(Path(run)/'admission.json')!=recomputed:raise ValidationError('Admission result changed or invalid')
    if recomputed['status']!='accepted':raise ValidationError('Judge is not admitted')
    if recomputed['config_sha256']!=digest(config) or recomputed['scope_sha256']!=scope(card):
        raise ValidationError('Admission does not cover this judge configuration or process/rubric')
    return {'status':'accepted','admission_sha256':recomputed['admission_sha256'],'source_manifest_sha256':sha(Path(run)/'manifest.json')}


def prepare_labels(card, responses):
    from .runs import jobs_for_responses
    jobs=jobs_for_responses(card,responses);_,rubric=task_card_inputs(card)
    return [{'id':j['id'],'card':j['card'],'candidate':j['candidate'],'category':'FILL_ME',
        'expected':{'criteria':{c['id']:None for c in rubric['criteria']},
                    'critical_errors':{c['id']:None for c in rubric['critical_errors']}},
        'annotation':{'source':'independent-human','reviewer':'','confirmed':False}}
        for j in jobs if j['response_status']=='ok']


def prepare_policy():
    return {key:([] if key=='required_categories' else '' if key in ['id','approved_by'] else None) for key in POLICY_FIELDS}
