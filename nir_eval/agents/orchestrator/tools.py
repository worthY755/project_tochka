"""Five business gates and an optional MCP gate; validated outcomes route the graph."""
from pathlib import Path
from ...business.schema import ValidationError,fields,string,digest,canonical
from ..common import copy_json,write,now
from ..runner.runrecord import collect
from ..knowledge import validate_entry,validate_search_result

TOOL_NAMES=('validate_and_forward','search_knowledge','run_selection','recover','finish')


def definitions(mcp=None):
    obj=lambda p:{'type':'object','properties':p,'required':list(p),'additionalProperties':False}
    specs={
      'validate_and_forward':obj({'target':{'type':'string','enum':['selector','runner','judge']},'payload':{'type':'object'}}),
      'search_knowledge':obj({'card_ref':{'type':'object'}}),
      'run_selection':obj({'run_ref':obj({'output_path':{'type':'string'}})}),
      'recover':obj({'failure':obj({'stage':{'type':'string'},'error':{'type':'string'}})}),
      'finish':obj({'summary':{'type':'string'}}),
    }
    names=TOOL_NAMES
    if mcp is not None and mcp.servers:
        names=(*names,'mcp_call')
        specs['mcp_call']=obj({'server':{'type':'string','enum':list(mcp.servers)},'tool':{'type':['string','null'],'description':'Advertised tool name; null discovers the catalog'},'arguments':{'type':'object'}})
    return [{'type':'function','function':{'name':name,'description':name.replace('_',' '),'parameters':specs[name]}} for name in names]


class ToolEnvironment:
    def __init__(self,export,runner,output,knowledge,*,reuse_from=None,mcp=None):
        self.export=export;self.runner=runner;self.output=Path(output);self.knowledge=knowledge;self.reuse_from=reuse_from;self.mcp=mcp

    def _card(self,value):
        if value!=self.export.card_ref():raise ValidationError('Card reference does not match confirmed export')
    def _run(self,state,value):
        fields(value,('output_path',));string(value['output_path'],4096)
        if not state.get('runner_complete') or state.get('run_ref')!=value:raise ValidationError('Run is not finished or reference differs')

    def _mcp_call(self,state,args):
        from .mcp import MCPError
        try:
            if state.get('mcp_recover_required'):raise ValidationError('Call recover before retrying MCP')
            fields(args,('server','tool','arguments'))
            result=self.mcp.call(args['server'],args['tool'],args['arguments'])
            state.update(mcp_calls=self.mcp.calls,mcp_failures=0)
            if state.get('failure',{} ) and state['failure']['stage']=='mcp':state['failure']=None
            return {'ok':True,'route':'llm','code':'mcp_result','data':result}
        except (ValidationError,MCPError) as exc:
            state['mcp_calls']=self.mcp.calls;state['mcp_failures']=state.get('mcp_failures',0)+1
            code=exc.code if isinstance(exc,MCPError) else 'mcp_validation_error'
            state['failure']={'stage':'mcp','error':code}
            if state['mcp_failures']>=3:state['mcp_recover_required']=True
            return {'ok':False,'route':'llm','code':'mcp_recovery_required' if state.get('mcp_recover_required') else code,
                'failure':state['failure'],'errors':[str(exc)] if isinstance(exc,ValidationError) else None,
                'details':getattr(exc,'details',None),'mcp_calls':self.mcp.calls}

    def dispatch(self,state,call):
        try:
            if not isinstance(call,dict) or call.get('invalid_arguments'):raise ValidationError('Invalid tool-call JSON')
            name=call.get('name');args=call.get('arguments')
            if name=='mcp_call' and self.mcp is not None:return self._mcp_call(state,args)
            if name not in TOOL_NAMES:raise ValidationError('Unknown tool')
            if name=='validate_and_forward':
                fields(args,('target','payload'));target=args['target'];payload=args['payload']
                if target not in ['selector','runner','judge']:raise ValidationError('Unknown target')
                if target=='judge':
                    self._run(state,payload)
                    return {'ok':True,'route':'llm','code':'engine_judgements_validated'}
                self._card(payload)
                if target=='selector':
                    state['selector_ready']=True
                    return {'ok':True,'route':'llm','code':'selector_ready'}
                if state.get('runner_called'):raise ValidationError('Runner already attempted; use an explicit new resume run')
                if state.get('search_result') is None and not state.get('fallback'):raise ValidationError('Search selector before requesting a fresh runner')
                state['runner_called']=True
                return {'ok':True,'route':'runner','code':'runner_authorized'}
            if name=='search_knowledge':
                fields(args,('card_ref',));self._card(args['card_ref'])
                if not state.get('selector_ready'):raise ValidationError('Selector forwarding has not been validated')
                if state.get('search_result') is None:
                    request={**self.export.card_ref(),'similarity_key':self.export.similarity_key(),'policy':self.export.policy}
                    result=self.knowledge.search(copy_json(request))
                    validate_search_result(result)
                    state['search_result']=copy_json(result)
                return {'ok':True,'route':'llm','code':'knowledge_result','knowledge':state['search_result']}
            if name=='run_selection':
                fields(args,('run_ref',));self._run(state,args['run_ref'])
                if state.get('selection') is None:
                    result=collect(args['run_ref']['output_path'],self.export.policy,validation_only=self.runner.validation_only)
                    state['selection']=result;write(self.output/'comparison.json',result)
                result=state['selection']
                if not state.get('knowledge_recorded'):
                    winner=result.get('selected')
                    entry={'schema_version':'knowledge-entry-v1','card_sha256':self.export.card_ref()['card_sha256'],
                        'process_name':self.export.card['process']['name'],'case_ids':[self.export.case['id']],
                        'similarity_key':self.export.similarity_key(),'policy':self.export.policy,
                        'winner':{k:winner[k] for k in ['model','configuration']} if winner else None,
                        'per_config_stats':result['candidates'],'coverage':winner['judge_coverage'] if winner else None,
                        'provenance':{'selection_sha256':digest(result),'sources':result['sources'],'validation_only':self.runner.validation_only},'recorded_at_utc':now()}
                    self.knowledge.record(validate_entry(entry));state['knowledge_recorded']=True
                return {'ok':True,'route':'llm','code':'selection_complete','status':result['status'],'selected':result.get('selected')}
            if name=='recover':
                fields(args,('failure',));fields(args['failure'],('stage','error'))
                failure=state.get('failure')
                if not failure or args['failure']!=failure:raise ValidationError('Recovery must refer to the current recorded failure')
                counts=state.setdefault('recover_counts',{});stage=failure['stage'];counts[stage]=counts.get(stage,0)+1
                if counts[stage]>2:return {'ok':False,'route':'fallback','code':'recovery_limit'}
                if stage=='mcp':
                    state.update(mcp_recover_required=False,mcp_failures=0)
                    return {'ok':True,'route':'llm','code':'inspect_mcp_failure_then_retry_within_budget','failure':failure}
                if stage=='runner':
                    return {'ok':True,'route':'llm','code':'explicit_resume_required','action':'report_unknown_or_start_a_new_authorized_resume'}
                return {'ok':True,'route':'llm','code':'retry_valid_tool','failure':failure}
            fields(args,('summary',));string(args['summary'],4000,nonempty=False)
            if state.get('selection') is None or not state.get('knowledge_recorded') or not state.get('runner_complete'):
                raise ValidationError('finish requires selection, recorded knowledge, and no pending runner')
            state['finished']=True
            state['status']=('incomplete_run' if state['selection']['status']=='unknown_due_to_interruption' else
                             'validation_only' if self.runner.validation_only else 'fallback_completed' if state.get('fallback') else 'completed')
            return {'ok':True,'route':'end','code':'finished','status':state['status'],'selection_status':state['selection']['status']}
        except ValidationError as exc:
            return {'ok':False,'route':'llm','code':'tool_rejected','errors':[str(exc)]}
        except Exception as exc:
            state['failure']={'stage':'selector' if call.get('name')=='search_knowledge' else 'selection','error':'stage_failed'}
            return {'ok':False,'route':'llm','code':'stage_failed','failure':state['failure'],'exception_type':type(exc).__name__}
