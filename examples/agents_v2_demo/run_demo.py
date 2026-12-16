#!/usr/bin/env python3
"""Owned fixtures only: document retrieval + MCP, zero LLM/API calls or charges."""
import argparse
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from nir_eval.agents.common import read,write,copy_json
from nir_eval.business.schema import digest,canonical
from nir_eval.process_analyst.schema import solver_case
from nir_eval.agents.runner.card_adapter import load_export
from nir_eval.agents.runner.node import RunnerNode
from nir_eval.agents.__main__ import demo_plan
from nir_eval.agents.orchestrator.graph import execute_graph
from nir_eval.agents.orchestrator.mcp import MCPManager
from nir_eval.agents.orchestrator.demo import ValidationRouter
from nir_eval.agents.orchestrator.transport import ToolResponse
from nir_eval.agents.knowledge import EmptyKnowledgeBase,JsonlKnowledgeStore


class FixtureRouter(ValidationRouter):
    model='v2-scripted-fixture-no-language-model'
    def __init__(self):self.actions=[{'server':'calc','tool':None,'arguments':{}},{'server':'calc','tool':'add','arguments':{'a':2,'b':3}}]
    def choose(self,messages,tools):
        if self.actions:
            args=self.actions.pop(0)
            return ToolResponse(tool_calls=[{'id':'mcp-'+str(len(self.actions)),'name':'mcp_call','arguments':args}])
        return super().choose(messages,tools)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',required=True);args=parser.parse_args()
    root=Path(args.output).resolve();root.mkdir(parents=True,exist_ok=False)
    card=copy_json(read(ROOT/'examples/agents_demo/export/task_card.json'))
    card['documents']=[{'name':'Условия','text':'# Доставка\n\n'+('Доставка по согласованию. Не обещайте точный срок.\n\n'*35)},
                       {'name':'Кратко','text':'Уточните способ получения.'}]
    exported=root/'export';exported.mkdir()
    for name,value in [('task_card.json',card),('cases.jsonl',solver_case(card)),('rubrics.jsonl',card['rubric']),('policy.json',card['policy']),
            ('confirmation.json',{'card_sha256':digest(card),'confirmed_at_utc':'2026-12-16T00:00:00+00:00','provenance':'synthetic-demo-confirmation','calls':[]})]:
        write(exported/name,value)
    library=root/'examples.jsonl'
    library.write_text(canonical({'input':card['case']['task'],'output':'Здравствуйте! Уточните, пожалуйста, условия.','tag':'synthetic-style'})+'\n',encoding='utf-8')
    export=load_export(exported);plan=demo_plan();plan['solvers'][0].update(techniques=['direct','rag-direct','rag-cot','few-shot','tot'],max_calls=5,
        few_shot_examples=str(library),tot={'branches':2,'max_tokens':256})
    plan['rag']={'threshold_tokens':100,'chunk_tokens':80,'overlap_fraction':.15,'top_k':2,'max_context_tokens':450}
    runner=RunnerNode(export,plan,validation_only=True)
    manager=MCPManager([{'name':'calc','command':sys.executable,'args':['-u',str(ROOT/'tests/mcp_fixture_server.py'),'normal'],'env_names':[]}],max_calls=1)
    output=root/'orchestration'
    result=execute_graph(export,runner,FixtureRouter(),output,knowledge=EmptyKnowledgeBase(JsonlKnowledgeStore(output/'knowledge_entries.jsonl')),mcp=manager)
    assert result['status']=='validation_only' and result['model_calls']==0 and result['mcp']['mcp_calls']==1
    assert runner.prepared['rag']['calls']==0
    assert [doc['rag_used'] for doc in runner.prepared['documents']]==[True,False]
    report={'validation_only':True,'external_network_calls':0,'model_calls':0,'rag':runner.prepared['rag'],
        'documents':runner.prepared['documents'],'token_count_basis':runner.prepared['token_count_basis'],
        'mcp':result['mcp'],'few_shot_source':runner.prepared['profiles'][0]['few_shot_source'],'selection':result['selection']['status']}
    write(root/'demo-summary.json',report);print(canonical(report));return 0


if __name__=='__main__':raise SystemExit(main())
