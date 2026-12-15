"""Normalize the separate agents.json from specification §7; never change TaskCard."""
from .common import copy_json
from ..business.schema import fields,ValidationError

PROVIDER_FIELDS=('base_url','api_key_env','timeout_seconds','input_price_per_million','output_price_per_million')


def normalize_config(value):
    fields(value,('orchestrator','judge'),('solver','solvers'))
    if ('solver' in value)==('solvers' in value):raise ValidationError('Specify solver or solvers, exactly one')
    defaults={}
    def setting(obj,key,default,path):
        if key in obj:return obj[key]
        defaults[path+'.'+key]=default
        return copy_json(default)
    def connection(obj,path):
        provider={'type':'openai-compatible',**{k:obj[k] for k in PROVIDER_FIELDS if k in obj}}
        for key,default in [('api_key_env','NIR_API_KEY'),('timeout_seconds',180)]:
            provider[key]=setting(obj,key,default,path)
        return provider
    solvers=value.get('solvers') if 'solvers' in value else [value['solver']]
    if not isinstance(solvers,list) or not solvers:raise ValidationError('Explicit solver list required')
    profiles=[]
    for i,solver in enumerate(solvers):
        fields(solver,('model','base_url','max_calls','repetitions'),('parameters','techniques','few_shot',*PROVIDER_FIELDS[1:]))
        name='solvers.'+str(i)
        profiles.append({'model':solver['model'],'provider':connection(solver,name),'max_calls':solver['max_calls'],
            'repetitions':solver['repetitions'],'parameters':setting(solver,'parameters',{},name),
            'techniques':setting(solver,'techniques',['direct','cot'],name),
            **({'few_shot':solver['few_shot']} if 'few_shot' in solver else {})})
    judge=value['judge'];fields(judge,('model','base_url','max_calls'),('parameters','max_tokens','structured_retries',*PROVIDER_FIELDS[1:]))
    if 'parameters' in judge and 'max_tokens' in judge:raise ValidationError('Use judge parameters or max_tokens, not both')
    if 'parameters' in judge:parameters=judge['parameters']
    else:parameters={'temperature':0,'max_tokens':setting(judge,'max_tokens',2048,'judge')}
    judge_config={'type':'generation-provider','model':judge['model'],'provider':connection(judge,'judge'),'parameters':parameters,
                  'max_calls':judge['max_calls'],'structured_retries':setting(judge,'structured_retries',0,'judge')}
    orch=value['orchestrator'];fields(orch,('model','base_url','max_llm_calls'),('max_steps','parameters',*PROVIDER_FIELDS[1:]))
    orchestrator={'provider':connection(orch,'orchestrator'),'model':orch['model'],'max_calls':orch['max_llm_calls'],
                  'max_steps':setting(orch,'max_steps',12,'orchestrator'),'parameters':setting(orch,'parameters',{},'orchestrator')}
    return {'runner':{'solvers':profiles,'judge':judge_config},'orchestrator':orchestrator,'defaults_applied':defaults}
