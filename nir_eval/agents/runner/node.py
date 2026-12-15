"""Thin wrapper: confirmed export -> existing scheduled solver + judge engine."""
from pathlib import Path
from datetime import datetime,timezone

from ...business.running import run_business_matrix,load_solver_config,load_judge_config
from ...business.schema import ValidationError,canonical,digest,fields,string
from ...business.providers import validate_config
from ...api_support import validate_api_config
from ...providers import ProviderUnavailable
from ..common import copy_json,write,read,sha,now,plain_filename
from .prompt_builder import build_prompt,technique_block
from .runrecord import runrecord


def validate_plan(plan,*,validation_only=False,allow_remote=False):
    fields(plan,('solvers','judge'))
    if not isinstance(plan['solvers'],list) or not plan['solvers']:raise ValidationError('At least one solver profile required')
    judge=validate_config(plan['judge'])
    if validation_only:
        if judge!={'type':'disabled'}:raise ValidationError('Validation demo must use disabled judge')
    elif judge.get('type')!='generation-provider' or judge.get('provider',{}).get('type')!='openai-compatible':
        raise ValidationError('Runner v1 needs an API judge separate from solver models')
    if not validation_only:
        if not {'max_calls','parameters'}<=judge.keys():raise ValidationError('Explicit judge max_calls and parameters required')
        if {'model','messages','tools','tool_choice','stream','parallel_tool_calls'} & judge['parameters'].keys():raise ValidationError('Reserved judge parameters')
        canonical(judge['parameters'])
    if not validation_only:validate_api_config(judge['provider'],allow_remote=allow_remote,require_key=True)
    seen=set();judge_calls=0;solver_calls=0
    for solver in plan['solvers']:
        fields(solver,('model','provider','parameters','techniques','repetitions','max_calls'),('few_shot',))
        string(solver['model'],200)
        if solver['model'] in seen or solver['model']==judge.get('model'):raise ValidationError('Solver IDs must be unique and separate from judge')
        seen.add(solver['model'])
        if not isinstance(solver['parameters'],dict) or {'model','messages','tools','tool_choice','stream','parallel_tool_calls'} & solver['parameters'].keys():raise ValidationError('Invalid solver parameters')
        canonical(solver['parameters'])
        validate_api_config(solver['provider'],allow_remote=allow_remote,require_key=not validation_only)
        if solver['provider'].get('type')!='openai-compatible':raise ValidationError('Only API solver profiles supported')
        techniques=solver['techniques']
        if not isinstance(techniques,list) or not techniques or any(x not in ['direct','cot','few-shot'] for x in techniques) or len(set(techniques))!=len(techniques):
            raise ValidationError('Explicit distinct solver techniques required')
        for name in ['repetitions','max_calls']:
            if type(solver[name]) is not int or not 1<=solver[name]<=10000:raise ValidationError('Explicit positive solver budget/repetitions required')
        for technique in techniques:technique_block(technique,solver.get('few_shot'))
        needed=len(techniques)*solver['repetitions']
        solver_calls+=needed
        judge_calls+=needed*(1+judge.get('structured_retries',0))
        if needed>solver['max_calls'] or (not validation_only and needed>judge.get('max_calls',100)):
            raise ValidationError('Planned matrix exceeds solver/judge call limits')

    if not validation_only and judge_calls>judge.get('max_calls',100):raise ValidationError('Whole judge matrix including allowed repairs exceeds max_calls')
    if solver_calls>10000:raise ValidationError('Native matrix supports at most 10000 pending jobs')


def validation_scheduler(jobs,max_concurrency,on_result,*,on_started=None):
    """Explicit no-network demo. Zero started/attempted model calls."""
    for job in jobs:
        error=ProviderUnavailable('api_validation_only');error.request_attempted=False
        on_result(job['job_id'],error,0)
    return {'scheduler':'validation-only-no-network','attempted_calls':0,'unattempted_calls':len(jobs)}


class RunnerNode:
    def __init__(self,export,plan,*,allow_remote=False,concurrency=4,validation_only=False):
        if type(concurrency) is not int or not 1<=concurrency<=32:raise ValidationError('Concurrency must be 1–32')
        validate_plan(plan,validation_only=validation_only,allow_remote=allow_remote)
        self.export=export;self.plan=copy_json(plan);self.allow_remote=allow_remote;self.concurrency=concurrency;self.validation_only=validation_only
        for solver in self.plan['solvers']:
            for technique in solver['techniques']:build_prompt(export.card,technique,solver.get('few_shot'))

    def solver_config(self,solver):
        return {'provider':solver['provider'],'model':solver['model'],'repetitions':solver['repetitions'],'max_calls':solver['max_calls'],
                'configurations':[{'name':'solver-base-v1-'+t,'parameters':solver['parameters'],
                    **({'instruction':block} if block else {})} for t in solver['techniques']
                    for block in [technique_block(t,solver.get('few_shot'))]]}

    def prompt_builder(self,solver):
        def build(case,configuration):
            if case!=self.export.case:raise ValidationError('Engine case differs from confirmed export')
            technique=configuration['name'].removeprefix('solver-base-v1-')
            return build_prompt(self.export.card,technique,solver.get('few_shot'))
        return build

    def validate_source(self,source,*,cache=False):
        """Check saved inputs and exact requested prompts before reusing evidence."""
        from ...business.schema import load_jsonl
        from ...resume import load_reusable_run
        root=Path(source).resolve();manifest=read(root/'experiment-manifest.json')
        names=[f'solver-{i:03d}' for i in range(len(self.plan['solvers']))]
        if manifest.get('planned_runs')!=names or manifest.get('state') not in {'running','interrupted','completed'}:
            raise ValidationError('Source experiment plan/state differs')
        if cache and (manifest['state']!='completed' or manifest.get('validation_only')):
            raise ValidationError('Cache is not completed model evidence')
        hashes=manifest.get('input_hashes')
        required={'cases.jsonl','rubrics.jsonl','judge.json','policy.json','experiment.json',*(n+'.json' for n in names)}
        if not isinstance(hashes,dict) or set(hashes)!=required:raise ValidationError('Source input snapshot is incomplete')
        for name,expected in hashes.items():
            path=root/'inputs'/plain_filename(name)
            if path.is_symlink() or sha(path)!=expected:raise ValidationError('Source input changed')
        if load_jsonl(root/'inputs/cases.jsonl')!=[self.export.case] or load_jsonl(root/'inputs/rubrics.jsonl')!=[self.export.rubric]:
            raise ValidationError('Source task/rubric differs from current confirmed card')
        if load_judge_config(root/'inputs/judge.json')!=self.plan['judge']:raise ValidationError('Source judge differs from requested judge')
        for name,solver in zip(names,self.plan['solvers']):
            cfg=self.solver_config(solver)
            if load_solver_config(root/'inputs'/(name+'.json'))!=cfg:raise ValidationError('Source solver matrix differs from requested matrix')
            if (root/name).is_dir():
                reusable=load_reusable_run(root/name,root/'inputs/cases.jsonl',root/'inputs/rubrics.jsonl',cfg,self.plan['judge'],
                                           prompt_builder=self.prompt_builder(solver),allow_validation=self.validation_only)
                if not cache:
                    for deadline in reusable['deadlines']:
                        try:
                            stamp=datetime.fromisoformat(deadline)
                            if stamp.tzinfo is None:raise ValueError()
                        except (TypeError,ValueError):raise ValidationError('Invalid saved retry deadline') from None
                        if stamp>datetime.now(timezone.utc):raise ValidationError('API retry deadline has not elapsed: '+stamp.isoformat())
            elif manifest['state']=='completed':raise ValidationError('Source run is missing')
        return root

    def run(self,output,*,reuse_from=None):
        root=Path(output).resolve()
        if root.exists():raise FileExistsError(str(root))
        if root==self.export.source or root.is_relative_to(self.export.source):raise ValidationError('Runner output must be outside analyst export')
        source=Path(reuse_from).resolve() if reuse_from else None
        if source and (root==source or root.is_relative_to(source)):raise ValidationError('Resume output must be outside source')
        if source:self.validate_source(source)
        root.mkdir(parents=True,exist_ok=False);inputs=root/'inputs';inputs.mkdir()
        for name,value in [('cases.jsonl',self.export.case),('rubrics.jsonl',self.export.rubric),('policy.json',self.export.policy)]:write(inputs/name,value)
        write(inputs/'judge.json',self.plan['judge']);names=[];specs=[]
        for index,solver in enumerate(self.plan['solvers']):
            name=f'solver-{index:03d}';names.append(name)
            cfg=self.solver_config(solver)
            write(inputs/(name+'.json'),cfg)
            builder=self.prompt_builder(solver)
            spec={'cases_path':inputs/'cases.jsonl','rubrics_path':inputs/'rubrics.jsonl','solver_path':inputs/(name+'.json'),
                  'judge_path':inputs/'judge.json','output':root/name,'allow_remote_solver':self.allow_remote,'allow_remote_judge':self.allow_remote,
                  'save_raw_judge':True,'prompt_builder':builder,'validation_only':self.validation_only}
            if source and (source/name).is_dir():spec['reuse_from']=source/name
            specs.append(spec)
        write(inputs/'experiment.json',{'schema_version':1,'solvers':[n+'.json' for n in names],'judge':'judge.json','policy':self.export.policy})
        manifest={'state':'running','planned_runs':names,'runs':[],'started_at_utc':now(),'validation_only':self.validation_only,
                  'input_hashes':{p.name:sha(p) for p in inputs.iterdir()},'card_sha256':digest(self.export.card)}
        write(root/'experiment-manifest.json',manifest)
        try:
            if self.validation_only:
                # Inject an explicitly labelled scheduler; no provider is invoked.
                run_business_matrix(specs,max_concurrency=self.concurrency,scheduler=validation_scheduler)
            else:run_business_matrix(specs,max_concurrency=self.concurrency)
            manifest.update(state='completed',runs=names,completed_at_utc=now());write(root/'experiment-manifest.json',manifest)
        except BaseException as exc:
            manifest.update(state='interrupted',runs=[n for n in names if (root/n/'manifest.json').exists()],failure_type=type(exc).__name__)
            write(root/'experiment-manifest.json',manifest);raise
        return runrecord(root,self.export.policy,validation_only=self.validation_only)

    def cached(self,hit):
        root=self.validate_source(hit['experiment'],cache=True)
        return runrecord(root,self.export.policy)
