"""The concrete selector plugs into unchanged graph/tools and verifies real engine fixtures."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from agents_fixture import export_to,plan,offline_engine,HAS_GRAPH
from test_agents_orchestrator import FakeOrchestratorLLM
from nir_eval.agents.runner.node import RunnerNode
from nir_eval.agents.orchestrator.graph import execute_graph
from nir_eval.model_selector.knowledge import KnowledgeBase,reference
from nir_eval.agents.common import copy_json
from nir_eval.model_selector._files import rows


@unittest.skipUnless(HAS_GRAPH,'agents extra not installed')
class IntegrationTests(unittest.TestCase):
    def test_miss_run_record_then_hit_without_graph_changes_or_new_matrix_calls(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);export=export_to(root/'card');runner=RunnerNode(export,plan(['direct']))
            first=root/'first';kb=KnowledgeBase(root/'knowledge',threshold=.8,record_experiment=first/'matrix',card_export=export.source)
            with offline_engine(export) as fixture:
                result=execute_graph(export,runner,FakeOrchestratorLLM(),first,knowledge=kb)
            self.assertEqual(result['status'],'completed');self.assertEqual(len(fixture.jobs),2)
            self.assertEqual(len(rows(root/'knowledge/knowledge_entries.jsonl')),1)
            self.assertIn('experiment',kb.search(reference(export)))
            second=root/'second';new_kb=KnowledgeBase(root/'knowledge',threshold=.8,record_experiment=second/'matrix',card_export=export.source)
            with offline_engine(export) as fixture:
                cached=execute_graph(export,runner,FakeOrchestratorLLM(),second,knowledge=new_kb)
            self.assertEqual(cached['status'],'completed');self.assertEqual(fixture.jobs,[])
            self.assertEqual(len(rows(root/'knowledge/knowledge_entries.jsonl')),1)


if __name__=='__main__':unittest.main()
