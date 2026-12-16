"""LangGraph routes from validated tool outcomes. The normal router is an LLM."""
from contextlib import contextmanager
from pathlib import Path
import sqlite3
import time

from .state import AgentState
from .tools import ToolEnvironment,definitions
from .prompts import SYSTEM,SYSTEM_V2,PROMPT_VERSION,PROMPT_SHA256,PROMPT_VERSION_V2,PROMPT_SHA256_V2
from .decisions import DecisionLog
from ...business.schema import ValidationError,canonical,digest
from ...providers import ProviderError
from ..common import copy_json,write


@contextmanager
def graph_dependencies(path):
    try:
        from langgraph.graph import StateGraph,START,END
        from langgraph.checkpoint.sqlite import SqliteSaver
        from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
        from langsmith import tracing_context
    except ImportError:raise ValidationError("Install the optional extra: pip install -e '.[agents]'") from None
    conn=sqlite3.connect(path,check_same_thread=False)
    try:
        serde=JsonPlusSerializer(pickle_fallback=False,allowed_json_modules=[],allowed_msgpack_modules=[])
        with tracing_context(enabled=False):yield StateGraph,START,END,SqliteSaver(conn,serde=serde)
    finally:conn.close()


def _execute_graph(export,runner,llm,output,*,knowledge,max_steps=12,max_calls=12,reuse_from=None,on_decision=None,mcp=None):
    if type(max_steps) is not int or not 1<=max_steps<=12 or type(max_calls) is not int or not 1<=max_calls<=100:
        raise ValidationError('Orchestrator limits: 1–12 steps, 1–100 call attempts')
    output=Path(output)
    if any((output/name).exists() for name in ['decisions.jsonl','checkpoints.sqlite','result.json','matrix','comparison.json','knowledge_entries.jsonl']):
        raise ValidationError('Orchestration evidence already exists; choose a fresh output directory')
    output.mkdir(parents=True,exist_ok=True)
    environment=ToolEnvironment(export,runner,output,knowledge,reuse_from=reuse_from,mcp=mcp)
    system=SYSTEM_V2 if mcp is not None and mcp.servers else SYSTEM
    model=llm.model;log=DecisionLog(output/'decisions.jsonl',model,on_decision,
        prompt_version=PROMPT_VERSION_V2 if system==SYSTEM_V2 else PROMPT_VERSION,
        system_prompt_sha256=PROMPT_SHA256_V2 if system==SYSTEM_V2 else PROMPT_SHA256)
    def context(state):
        return {'card_ref':state['card_ref'],'step':state['step'],'max_steps':max_steps,
            'selector_ready':state.get('selector_ready',False),'search_result':state.get('search_result'),
            'runner_complete':state.get('runner_complete',False),'run_ref':state.get('run_ref'),
            'selection_status':state.get('selection',{}).get('status') if state.get('selection') else None,
            'failure':state.get('failure'),'last_tool_result':state.get('outcome')}
    def decide(state):
        state=copy_json(state)
        if state['step']>=max_steps or state['llm_calls']>=max_calls:
            state.update(status='orchestrator_budget_exhausted',outcome={'route':'end','code':'budget_exhausted'})
            log.record(state,None,state['outcome'],phase='stop');return state
        messages=[{'role':'system','content':system},*state['messages'],{'role':'user','content':canonical(context(state))}]
        if len(canonical(messages).encode('utf-8'))>200000:
            state.update(status='context_limit_exceeded',outcome={'route':'end','code':'context_limit_exceeded'})
            log.record(state,None,state['outcome'],phase='stop');return state
        state['step']+=1;state['llm_calls']+=1;started=time.monotonic()
        try:
            reply=llm.choose(messages,definitions(mcp))
            state['reply_metadata']=reply.metadata
            if not getattr(llm,'is_fixture',False):
                if reply.metadata.get('request_attempted') is True:state['api_requests_attempted']+=1
                elif reply.metadata.get('request_attempted') is not False:state['request_attempts_unknown']+=1
            call=reply.tool_calls[0] if len(reply.tool_calls)==1 else {'name':'','arguments':None,'invalid_arguments':True,'received_calls':reply.tool_calls}
            state['pending_call']=call
            # Only actual tool-call messages enter assistant history, never prose as a decision.
            if len(reply.tool_calls)==1 and not call.get('invalid_arguments'):
                state['messages'].append({'role':'assistant','content':None,'tool_calls':[{'id':call['id'],'type':'function','function':{'name':call['name'],'arguments':canonical(call['arguments'])}}]})
            else:state['messages'].append({'role':'assistant','content':'[no valid single tool call]'})
            state['reply_usage']=reply.usage;state['reply_latency']=time.monotonic()-started;state['reply_prompt_sha256']=digest(messages)
        except ProviderError as exc:
            state['pending_call']={'name':'','arguments':None,'invalid_arguments':True}
            state['failure']={'stage':'orchestrator','error':'provider_unavailable'}
            attempted=False if getattr(llm,'is_fixture',False) else getattr(exc,'request_attempted',None)
            if attempted is True:state['api_requests_attempted']+=1
            elif attempted is None:state['request_attempts_unknown']+=1
            state['reply_metadata']={'request_attempted':attempted,'cost_usd':None,'cost_basis':'unknown'}
            state['reply_usage']={};state['reply_latency']=time.monotonic()-started;state['reply_prompt_sha256']=digest(messages)
            state['messages'].append({'role':'assistant','content':'[orchestrator request failed; outcome/cost may be unknown]'})
        return state
    def dispatch(state,*,fallback=False):
        state=copy_json(state);call=state['pending_call']
        signature=digest({'name':call.get('name'),'arguments':call.get('arguments')})
        state['identical_calls']=state.get('identical_calls',0)+1 if signature==state.get('previous_call') else 1
        state['previous_call']=signature
        if call.get('name')=='mcp_call' and mcp is not None:
            log.record(state,mcp.redact(call),{'status':'started','mcp_calls':mcp.calls},phase='mcp_started')
        if not fallback and state['identical_calls']>=3:
            if call.get('name')=='mcp_call' and state.get('mcp_failures',0)>=2:
                state['mcp_recover_required']=True
                outcome={'ok':False,'route':'llm','code':'mcp_recovery_required','failure':state.get('failure')}
            else:outcome={'ok':False,'route':'fallback','code':'tool_cycle'}
        else:outcome=environment.dispatch(state,call)
        if outcome['ok']:state['invalid_streak']=0
        else:
            state['invalid_streak']=state.get('invalid_streak',0)+1
            if call.get('name')=='mcp_call' and state.get('mcp_recover_required'):
                outcome['route']='llm';state['invalid_streak']=0
            elif state['invalid_streak']>=3:outcome['route']='fallback'
        state['outcome']=outcome
        log.record(state,mcp.redact(call) if mcp is not None else call,outcome,phase='fallback' if fallback else 'tool',
            latency=state.get('reply_latency') if not fallback else None,usage=state.get('reply_usage') if not fallback else {},
            prompt_sha256=state.get('reply_prompt_sha256') if not fallback else None,metadata=state.get('reply_metadata') if not fallback else None)
        if call.get('id') and not call.get('invalid_arguments'):
            state['messages'].append({'role':'tool','tool_call_id':call['id'],'content':canonical(outcome)})
        else:state['messages'].append({'role':'user','content':('Environment fallback: ' if fallback else 'Environment rejected the decision: ')+canonical(outcome)})
        return state
    def run(state):
        state=copy_json(state);start=time.monotonic();matrix=output/'matrix'
        log.record(state,state['pending_call'],{'status':'started'},phase='runner_started')
        try:
            hit=state.get('search_result') or {}
            if 'experiment' in hit:
                try:record=runner.cached(hit)
                except (ValidationError,OSError):record=runner.run(matrix,reuse_from=reuse_from)
            else:record=runner.run(matrix,reuse_from=reuse_from)
            state['run_record']=record;state['run_ref']={'output_path':record['output_path']};state['runner_complete']=True
            state['outcome']={'ok':True,'route':'llm','code':'runner_complete','state':record['state']}
        except Exception as exc:
            state['failure']={'stage':'runner','error':'runner_failed'}
            if (matrix/'experiment-manifest.json').exists():
                state['runner_complete']=True;state['run_ref']={'output_path':str(matrix.resolve())}
            state['outcome']={'ok':False,'route':'llm','code':'runner_failed','failure':state['failure'],'exception_type':type(exc).__name__}
        log.record(state,state['pending_call'],state['outcome'],phase='runner_finished',latency=time.monotonic()-start)
        return state
    def fallback(state):
        state=copy_json(state);state['fallback']=True
        if state['llm_calls']>=max_calls:
            state.update(status='orchestrator_budget_exhausted',outcome={'route':'end','code':'budget_exhausted'})
            log.record(state,None,state['outcome'],phase='stop');return state
        needed=(not state.get('runner_called'))+(state.get('selection') is None)+(not state.get('finished'))
        if state['step']+needed>max_steps or state.get('runner_called') and not state.get('runner_complete'):
            state.update(status='incomplete_fallback',outcome={'route':'end','code':'cannot_complete_fallback_safely'})
            log.record(state,None,state['outcome'],phase='stop');return state
        if not state.get('runner_called'):call={'name':'validate_and_forward','arguments':{'target':'runner','payload':state['card_ref']}}
        elif state.get('selection') is None:call={'name':'run_selection','arguments':{'run_ref':state['run_ref']}}
        else:call={'name':'finish','arguments':{'summary':'Bounded deterministic recovery; see measured selection.'}}
        state['step']+=1;state['pending_call']=call
        return dispatch(state,fallback=True)
    def route(state):
        result=state['outcome']['route']
        if result=='end':return 'end'
        if result=='runner':return 'runner'
        if result=='fallback' or state.get('fallback'):return 'fallback'
        return 'llm'
    initial={'messages':[],'card_ref':export.card_ref(),'step':0,'llm_calls':0,'api_requests_attempted':0,'request_attempts_unknown':0,'selector_ready':False,
        'search_result':None,'runner_called':False,'runner_complete':False,'run_ref':None,'selection':None,
        'knowledge_recorded':False,'finished':False,'invalid_streak':0,'identical_calls':0,'recover_counts':{},
        'failure':None,'fallback':False,'status':'running','outcome':{'route':'llm'}}
    with graph_dependencies(output/'checkpoints.sqlite') as (StateGraph,START,END,saver):
        graph=StateGraph(AgentState)
        graph.add_node('llm',decide);graph.add_node('tool',dispatch);graph.add_node('runner',run);graph.add_node('fallback',fallback)
        graph.add_edge(START,'llm');graph.add_conditional_edges('llm',lambda s:'end' if s['outcome'].get('route')=='end' else 'tool',{'end':END,'tool':'tool'})
        for name in ['tool','runner','fallback']:graph.add_conditional_edges(name,route,{'end':END,'llm':'llm','runner':'runner','fallback':'fallback'})
        compiled=graph.compile(checkpointer=saver)
        state=compiled.invoke(initial,{'configurable':{'thread_id':'orchestration'},'recursion_limit':100})
    result={'schema_version':'agents-result-v1','status':state['status'],'selection':state.get('selection'),
        'model_calls':state['api_requests_attempted'] if not state['request_attempts_unknown'] else None,
        'llm_call_attempts':state['llm_calls'],'request_attempts_unknown':state['request_attempts_unknown'],'router_steps':state['step'],
        'validation_only':runner.validation_only,'finished':state.get('finished',False)}
    return result


def execute_graph(export,runner,llm,output,*,knowledge,max_steps=12,max_calls=12,reuse_from=None,on_decision=None,mcp=None):
    try:
        result=_execute_graph(export,runner,llm,output,knowledge=knowledge,max_steps=max_steps,max_calls=max_calls,
                              reuse_from=reuse_from,on_decision=on_decision,mcp=mcp)
    finally:
        if mcp is not None:mcp.close()
    if mcp is not None:result['mcp']=mcp.summary()
    write(Path(output)/'result.json',result)
    return result
