"""MCP lifecycle and guards using an owned stdio calculator, without model/network calls."""
import os
from pathlib import Path
import sys
import time
import unittest
from unittest.mock import patch
from nir_eval.agents.orchestrator.mcp import MCPManager,MCPError
from nir_eval.agents.orchestrator.mcp_schema import validate
from nir_eval.business.schema import ValidationError


def settings(mode='normal'):
    return [{'name':'calc','command':sys.executable,'args':['-u',str(Path(__file__).with_name('mcp_fixture_server.py')),mode],
             'env_names':['TOCHKA_MCP_FIXTURE_SECRET']}]


class MCPTests(unittest.TestCase):
    def manager(self,mode='normal',**kwargs):
        manager=MCPManager(settings(mode),**kwargs);self.addCleanup(manager.close);return manager
    def test_lazy_initialize_catalog_call_and_explicit_close(self):
        manager=self.manager();self.assertEqual(manager.clients,{})
        catalog=manager.call('calc',None,{})
        self.assertIn('add',[tool['name'] for tool in catalog['tools']]);self.assertEqual(manager.calls,0)
        result=manager.call('calc','add',{'a':2,'b':3})
        self.assertEqual(result['result']['structuredContent']['value'],5);self.assertEqual(manager.calls,1)
        process=manager.clients['calc'].process;manager.close()
        self.assertIsNotNone(process.poll());self.assertTrue(process.stdout.closed);self.assertTrue(process.stderr.closed)
        self.assertTrue(all(not thread.is_alive() for thread in manager.clients['calc'].readers))
        with self.assertRaises(MCPError):manager.call('calc','add',{'a':1,'b':2})
    def test_unknown_server_never_starts_anything(self):
        manager=self.manager()
        with self.assertRaises(ValidationError):manager.call('other','add',{})
        self.assertEqual(manager.clients,{})
    def test_unknown_tool_invalid_schema_and_invalid_args_do_not_call_tools(self):
        manager=self.manager()
        with self.assertRaises(MCPError) as caught:manager.call('calc','invented',{})
        self.assertIn('add',caught.exception.details['available_tools'])
        for tool,args in [('add',{'a':True,'b':1}),('add',{'a':1}),('add',{'a':1,'b':2,'extra':3}),('unsafe_schema',{'x':'foo'})]:
            with self.subTest(tool=tool),self.assertRaises(ValidationError):manager.call('calc',tool,args)
        self.assertEqual(manager.calls,0)
    def test_budget_counts_failed_attempts_and_refuses_before_tool_request(self):
        manager=self.manager(max_calls=1)
        with self.assertRaises(MCPError):manager.call('calc','failure',{})
        self.assertEqual(manager.calls,1)
        with self.assertRaises(MCPError) as caught:manager.call('calc','add',{'a':1,'b':2})
        self.assertEqual(caught.exception.code,'mcp_budget_exhausted');self.assertEqual(manager.calls,1)
    def test_timeout_closes_child_and_handles(self):
        manager=self.manager(timeout_seconds=.3);manager.call('calc',None,{})
        process=manager.clients['calc'].process;start=time.monotonic()
        with self.assertRaises(MCPError) as caught:manager.call('calc','wait',{})
        self.assertEqual(caught.exception.code,'mcp_timeout');self.assertLess(time.monotonic()-start,5)
        self.assertIsNotNone(process.poll());self.assertTrue(process.stdout.closed)
    def test_malformed_or_incompatible_servers_are_closed(self):
        for mode in ['bad-json','bad-version']:
            manager=self.manager(mode)
            with self.subTest(mode=mode),self.assertRaises(MCPError):manager.call('calc',None,{})
            self.assertIsNotNone(manager.clients['calc'].process.poll())
    def test_secret_values_are_redacted_even_after_rotation_before_lazy_start(self):
        with patch.dict(os.environ,{'TOCHKA_MCP_FIXTURE_SECRET':'fixture-first'}):manager=self.manager()
        with patch.dict(os.environ,{'TOCHKA_MCP_FIXTURE_SECRET':'fixture-rotated'}):
            result=manager.call('calc','secret',{})
            self.assertNotIn('fixture-rotated',str(result));self.assertIn('REDACTED_MCP_ENV',str(result))
    def test_schema_subset_checks_every_assertion_and_never_ignores_unknown(self):
        validate({'x':[1,2]}, {'type':'object','properties':{'x':{'type':'array','items':{'type':'integer'},'uniqueItems':True}},'required':['x'],'additionalProperties':False})
        validate(1.0,{'enum':[1]})
        for value,schema in [([1,1.0],{'type':'array','uniqueItems':True}),('abc',{'pattern':'.*'}),
                             (True,{'type':'number'}),(5,{'maximum':4}),('abc',{'maxLength':2}),
                             (1,{'oneOf':[{'type':'number'},{'type':'integer'}]})]:
            with self.subTest(value=value),self.assertRaises(ValidationError):validate(value,schema)


from agents_fixture import HAS_GRAPH


@unittest.skipUnless(HAS_GRAPH,'agents extra not installed')
class MCPGraphTests(unittest.TestCase):
    def setUp(self):
        import tempfile
        from agents_fixture import export_to,plan
        from nir_eval.agents.runner.node import RunnerNode
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup);self.root=Path(self.temp.name)
        self.export=export_to(self.root/'export');self.runner=RunnerNode(self.export,plan(['direct']))
    def run_graph(self,script,**limits):
        from test_agents_orchestrator import FakeOrchestratorLLM
        from agents_fixture import offline_engine
        from nir_eval.agents.orchestrator.graph import execute_graph
        from nir_eval.agents.knowledge import EmptyKnowledgeBase,JsonlKnowledgeStore
        manager=MCPManager(settings(),max_calls=1)
        self.addCleanup(manager.close)
        with offline_engine(self.export):
            result=execute_graph(self.export,self.runner,FakeOrchestratorLLM(*script),self.root/'graph',
                knowledge=EmptyKnowledgeBase(JsonlKnowledgeStore(self.root/'graph/knowledge_entries.jsonl')),mcp=manager,**limits)
        return result,manager
    def test_sixth_gate_logs_results_version_and_closes_process(self):
        from nir_eval.business.schema import load_jsonl,canonical
        from nir_eval.agents.orchestrator.prompts import PROMPT_SHA256_V2
        from nir_eval.agents.orchestrator.tools import definitions
        script=[('mcp_call',{'server':'calc','tool':None,'arguments':{}}),('mcp_call',{'server':'calc','tool':'add','arguments':{'a':4,'b':5}})]
        result,manager=self.run_graph(script)
        self.assertEqual(len(definitions(manager)),6);self.assertEqual(len(definitions()),5)
        self.assertEqual(result['status'],'completed');self.assertEqual(result['mcp']['mcp_calls'],1)
        self.assertTrue(result['mcp']['servers']['calc']['closed'])
        log=load_jsonl(self.root/'graph/decisions.jsonl')
        self.assertTrue(all(r['system_prompt_sha256']==PROMPT_SHA256_V2 for r in log))
        self.assertIn('structuredContent',canonical(log));self.assertIn('mcp_started',canonical(log))
    def test_three_invalid_attempts_require_recover_before_new_call(self):
        from nir_eval.business.schema import load_jsonl
        bad=('mcp_call',{'server':'not-whitelisted','tool':'add','arguments':{}})
        result,manager=self.run_graph([bad,bad,bad,lambda s:('recover',{'failure':s['failure']}),
            ('mcp_call',{'server':'calc','tool':'add','arguments':{'a':1,'b':2}})])
        codes=[r['result'].get('code') for r in load_jsonl(self.root/'graph/decisions.jsonl')]
        self.assertIn('mcp_recovery_required',codes);self.assertIn('inspect_mcp_failure_then_retry_within_budget',codes)
        self.assertEqual(result['status'],'completed');self.assertEqual(manager.calls,1)
    def test_budget_exit_closes_mcp_without_hidden_runner(self):
        script=[('mcp_call',{'server':'calc','tool':'add','arguments':{'a':1,'b':2}})]
        result,manager=self.run_graph(script,max_calls=1)
        self.assertEqual(result['status'],'orchestrator_budget_exhausted');self.assertIsNone(result['selection'])
        self.assertIsNotNone(manager.clients['calc'].process.poll());self.assertFalse((self.root/'graph/matrix').exists())
    def test_graph_exception_still_closes_mcp(self):
        from nir_eval.agents.orchestrator.graph import execute_graph
        from nir_eval.agents.knowledge import EmptyKnowledgeBase
        manager=MCPManager(settings());manager.call('calc',None,{})
        with self.assertRaises(ValidationError):execute_graph(self.export,self.runner,None,self.root/'invalid',knowledge=EmptyKnowledgeBase(),mcp=manager,max_steps=100)
        self.assertTrue(manager.closed);self.assertIsNotNone(manager.clients['calc'].process.poll())


if __name__=='__main__':unittest.main()
