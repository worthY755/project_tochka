"""Normalize the separate agents.json from specification §7; never change TaskCard."""
from pathlib import Path
from .common import copy_json
from ..business.schema import fields,ValidationError

PROVIDER_FIELDS=('base_url','api_key_env','timeout_seconds','input_price_per_million','output_price_per_million')


def normalize_config(value,*,base="."):
    fields(value,('orchestrator','judge'),('solver','solvers','rag','mcp_servers','max_mcp_calls','mcp_timeout_seconds'))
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
        fields(solver,('model','base_url','max_calls','repetitions'),('parameters','techniques','few_shot','few_shot_examples','tot',*PROVIDER_FIELDS[1:]))
        name='solvers.'+str(i)
        profiles.append({'model':solver['model'],'provider':connection(solver,name),'max_calls':solver['max_calls'],
            'repetitions':solver['repetitions'],'parameters':setting(solver,'parameters',{},name),
            'techniques':setting(solver,'techniques',['direct','cot'],name),
            **({'few_shot':solver['few_shot']} if 'few_shot' in solver else {})})
    for solver,profile in zip(solvers,profiles):
        if 'few_shot_examples' in solver:
            from ..business.schema import string
            string(solver['few_shot_examples'],4096)
            profile['few_shot_examples']=str((Path(base)/solver['few_shot_examples']).resolve())
        if 'tot' in solver:profile['tot']=copy_json(solver['tot'])
    judge=value['judge'];fields(judge,('model','base_url','max_calls'),('parameters','max_tokens','structured_retries',*PROVIDER_FIELDS[1:]))
    if 'parameters' in judge and 'max_tokens' in judge:raise ValidationError('Use judge parameters or max_tokens, not both')
    if 'parameters' in judge:parameters=judge['parameters']
    else:parameters={'temperature':0,'max_tokens':setting(judge,'max_tokens',2048,'judge')}
    judge_config={'type':'generation-provider','model':judge['model'],'provider':connection(judge,'judge'),'parameters':parameters,
                  'max_calls':judge['max_calls'],'structured_retries':setting(judge,'structured_retries',0,'judge')}
    orch=value['orchestrator'];fields(orch,('model','base_url','max_llm_calls'),('max_steps','parameters',*PROVIDER_FIELDS[1:]))
    orchestrator={'provider':connection(orch,'orchestrator'),'model':orch['model'],'max_calls':orch['max_llm_calls'],
                  'max_steps':setting(orch,'max_steps',12,'orchestrator'),'parameters':setting(orch,'parameters',{},'orchestrator')}
    runner={'solvers':profiles,'judge':judge_config}
    if 'rag' in value:
        from .rag.pipeline import settings
        runner['rag']=settings(value['rag'],needs_documents=any(t.startswith('rag-') for s in profiles for t in s['techniques']))
        if runner['rag']['cache_dir'] is not None:runner['rag']['cache_dir']=str((Path(base)/runner['rag']['cache_dir']).resolve())
        for key,item in runner['rag'].items():
            if key not in (value['rag'] or {}):defaults['rag.'+key]=item
    from .orchestrator.mcp import validate_servers,MCPManager
    mcp={'servers':value.get('mcp_servers',[]),'max_calls':setting(value,'max_mcp_calls',6,'config'),'timeout_seconds':setting(value,'mcp_timeout_seconds',10,'config')}
    validate_servers(mcp['servers'])
    MCPManager(**mcp).close()  # Validate budgets without starting a process.
    return {'runner':runner,'orchestrator':orchestrator,'defaults_applied':defaults,'mcp':mcp}
