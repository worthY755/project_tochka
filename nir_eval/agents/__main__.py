"""Run the LLM orchestrator or an explicitly labelled no-network validation demo."""
import argparse
from importlib.metadata import version
from pathlib import Path
import platform
import shutil
import sys

from .runner.card_adapter import load_export
from .runner.node import RunnerNode
from .orchestrator.demo import ValidationRouter
from .orchestrator.transport import ConfiguredRouter
from .knowledge import EmptyKnowledgeBase,JsonlKnowledgeStore
from .common import read,write,copy_json,sha
from .config import normalize_config
from ..business.schema import ValidationError,canonical,digest


def demo_plan():
    return {'solvers':[{'model':'validation-solver-not-executed','provider':{'type':'openai-compatible','base_url':'http://127.0.0.1:9/v1'},
        'parameters':{'temperature':0,'max_tokens':128},'techniques':['direct','cot','few-shot'],'repetitions':1,'max_calls':3,
        'few_shot':{'input':'Спросите о доступности каталога.','output':'Здравствуйте! Подскажите, пожалуйста, доступен ли каталог. Спасибо!'}}], 'judge':{'type':'disabled'}}


def main(argv=None):
    p=argparse.ArgumentParser(description='Tochka: LLM-оркестратор и прогонщик')
    p.add_argument('--card',required=True,help='Папка подтверждённого экспорта аналитика')
    p.add_argument('--output',required=True);p.add_argument('--config',help='Отдельный agents.json: orchestrator, solver/solvers, judge')
    p.add_argument('--concurrency',type=int,default=4)
    p.add_argument('--allow-remote',action='store_true');p.add_argument('--reuse-from');p.add_argument('--demo',action='store_true',help='Сквозная валидация без сети, не LLM-измерения')
    args=p.parse_args(argv)
    try:
        export=load_export(args.card)  # Always before transport creation or any network.
        raw_config=read(args.config) if args.config else None
        cfg=normalize_config(raw_config,base=Path(args.config).parent) if raw_config is not None else None
        validation=args.demo or cfg is None
        plan=demo_plan() if validation else copy_json(cfg['runner']) if cfg else None
        if plan is None:raise ValidationError('Provide --config with an explicit runner plan')
        orch=cfg['orchestrator'] if cfg else None
        if validation and orch:raise ValidationError('Demo does not call an orchestrator API')
        if export.confirmation.get('provenance')=='synthetic-demo-confirmation' and not validation:
            raise ValidationError('Synthetic demo confirmation cannot authorize production calls')
        output=Path(args.output).resolve()
        if output.exists() or output==export.source or output.is_relative_to(export.source):raise ValidationError('Output must be new and outside export')
        reuse=None
        if args.reuse_from:
            source=Path(args.reuse_from).resolve()
            if output==source or output.is_relative_to(source):raise ValidationError('Output must be outside resume source')
            reuse=source/'matrix' if (source/'matrix').is_dir() else source
        # Optional imports stay isolated. Missing extras fail before output/network.
        from .orchestrator.graph import execute_graph
        try:
            import langgraph.graph
            import langgraph.checkpoint.sqlite
        except ImportError:raise ValidationError("Install agents extra: pip install -e '.[agents]'") from None
        runner=RunnerNode(export,plan,allow_remote=args.allow_remote,concurrency=args.concurrency,validation_only=validation)
        if reuse:runner.validate_source(reuse)
        llm=ValidationRouter() if validation else ConfiguredRouter(orch,args.allow_remote)
        mcp=None
        if cfg and cfg.get('mcp',{}).get('servers'):
            from .orchestrator.mcp import MCPManager
            mcp=MCPManager(**cfg['mcp'])
        output.mkdir(parents=True,exist_ok=False)
        snapshots=output/'analyst-export';snapshots.mkdir()
        for name,value in [('task_card.json',export.card),('cases.jsonl',export.case),('rubrics.jsonl',export.rubric),('policy.json',export.policy),('confirmation.json',export.confirmation)]:write(snapshots/name,value)
        saved_config={'runner':plan,'orchestrator':orch,'validation_only':validation,
                      'source_config':raw_config,'defaults_applied':cfg['defaults_applied'] if cfg else {}}
        write(output/'agents-config.json',saved_config)
        slots=sum(len(s['techniques'])*s['repetitions'] for s in plan['solvers'])
        execution_plan={'solver_attempt_slots':slots,'max_new_solver_calls':0 if validation else slots,
                        'max_new_judge_calls':0 if validation else slots*(1+plan['judge'].get('structured_retries',0)),
                        'max_orchestrator_api_calls':0 if validation else orch['max_calls'],'concurrency':args.concurrency,
                        'resume_may_reuse_verified_results':reuse is not None}
        if runner.v2_enabled:
            profile=plan.get('rag',{}).get('embeddings')
            execution_plan['rag']={'max_calls':profile['max_calls'] if profile else 0,'calls':None,'scope':'separate embedding API attempts'}
        if mcp is not None:execution_plan['mcp']={'max_mcp_calls':mcp.max_calls,'mcp_calls':None}
        from ..provenance import source_hashes
        from .orchestrator.prompts import PROMPT_SHA256,PROMPT_SHA256_V2
        manifest={'schema_version':'agents-orchestration-v1','state':'running','validation_only':validation,
                  'card_sha256':digest(export.card),'agents_config_sha256':sha(output/'agents-config.json'),
                  'orchestrator_prompt_sha256':PROMPT_SHA256_V2 if mcp is not None else PROMPT_SHA256,'code_sha256':source_hashes(),
                  'runtime':{'python':platform.python_version(),'platform':platform.platform(),
                             **{name:version(name) for name in ['langgraph','langgraph-checkpoint','langgraph-checkpoint-sqlite']}},
                  'execution_plan':execution_plan,
                  'resume_source':str(reuse) if reuse else None}
        write(output/'orchestration-manifest.json',manifest)
        if args.reuse_from:
            history=output/'history';history.mkdir();shutil.copytree(Path(args.reuse_from),history/'source')
        knowledge=EmptyKnowledgeBase(JsonlKnowledgeStore(output/'knowledge_entries.jsonl'))
        print(canonical({'phase':'plan','validation_only':validation,**execution_plan}),flush=True)
        try:
            result=execute_graph(export,runner,llm,output,knowledge=knowledge,
                max_steps=12 if validation else orch['max_steps'],max_calls=12 if validation else orch['max_calls'],reuse_from=reuse,mcp=mcp,
                on_decision=lambda row:print(canonical({'step':row['step'],'phase':row['phase'],
                    'tool':(row['tool_call'] or {}).get('name'),'result':row['result']}),flush=True))
        except BaseException as exc:
            manifest.update(state='interrupted',failure_type=type(exc).__name__)
            if mcp is not None:manifest['mcp']=mcp.summary()
            write(output/'orchestration-manifest.json',manifest)
            raise
        manifest.update(state=result['status'],result_sha256=sha(output/'result.json'))
        if mcp is not None:manifest['mcp']=mcp.summary()
        if runner.prepared is not None:
            manifest['rag']=runner.prepared['rag'];manifest['token_count_basis']=runner.prepared['token_count_basis']
        write(output/'orchestration-manifest.json',manifest)
        print(canonical({'status':result['status'],'output':str(output),'selection_status':(result['selection'] or {}).get('status'),
                         'actual_orchestrator_calls':result['model_calls']}))
        return 0 if result['status'] in {'completed','fallback_completed','validation_only'} else 3
    except (ValidationError,OSError) as exc:
        print('Ошибка: '+(str(exc) if isinstance(exc,ValidationError) else 'Не удалось прочитать или создать файлы.'),file=sys.stderr);return 2
    except KeyboardInterrupt:
        print('Прервано. Ответ и расход отправленных запросов могут быть неизвестны. Для resume используйте новую папку.',file=sys.stderr);return 130


if __name__=='__main__':raise SystemExit(main())
