"""Confirmed contracts, prompt isolation, native engine and immutable resume, without network."""
import io
from pathlib import Path
import tempfile
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

from agents_fixture import export_to,plan,offline_engine,EXAMPLE,HAS_GRAPH
from nir_eval.agents.common import read,write,sha,copy_json
from nir_eval.agents.runner.card_adapter import load_export
from nir_eval.agents.runner.prompt_builder import build_prompt,BASE,COT,PROMPT_VERSION
from nir_eval.agents.runner.node import RunnerNode
from nir_eval.agents.runner.runrecord import collect
from nir_eval.agents.__main__ import main,demo_plan
from nir_eval.agents.config import normalize_config
from nir_eval.business.schema import ValidationError,load_jsonl,digest,canonical
from nir_eval.business_selection import load_business_evidence
from nir_eval.providers import ProviderUnavailable


class RunnerTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup);self.root=Path(self.temp.name)
        self.export=export_to(self.root/'export')

    def test_policy_identity_with_both_time_limits_and_explicit_null(self):
        export=export_to(self.root/'second',lambda c:c['policy'].update(min_tasks=7,max_mean_solver_latency_seconds=3,max_mean_total_latency_seconds=9,max_mean_cost_usd=None))
        self.assertEqual(export.policy,export.card['policy'])
        self.assertEqual(export.policy['min_tasks'],7);self.assertEqual(export.policy['max_mean_solver_latency_seconds'],3)
        self.assertEqual(export.policy['max_mean_total_latency_seconds'],9);self.assertIsNone(export.policy['max_mean_cost_usd'])
        self.assertEqual(len(export.policy),10)

    def test_rejects_unconfirmed_changed_or_wrong_version_export_before_any_request(self):
        with patch('urllib.request.OpenerDirector.open',side_effect=AssertionError('HTTP forbidden')) as http:
            for i,change in enumerate([
                lambda p:write(p/'confirmation.json',{}),
                lambda p:write(p/'task_card.json',{**read(p/'task_card.json'),'schema_version':'future-v2'}),
                lambda p:write(p/'policy.json',{}),
                lambda p:write(p/'cases.jsonl',{**read(p/'cases.jsonl'),'task':'Changed'}),
                lambda p:write(p/'rubrics.jsonl',{}),
                lambda p:write(p/'confirmation.json',{'card_sha256':digest(self.export.card),'confirmed_at_utc':'2026-12-15T00:00:00'}),
            ]):
                import shutil
                path=self.root/str(i);shutil.copytree(self.export.source,path);change(path)
                with self.subTest(i=i),self.assertRaises(ValidationError):load_export(path)
            http.assert_not_called()

    def test_changed_card_invalidates_previous_confirmation(self):
        card=copy_json(self.export.card);card['case']['task']='Изменённая задача'
        write(self.export.source/'task_card.json',card)
        with self.assertRaises(ValidationError):load_export(self.export.source)

    def test_shared_base_only_technique_differs_and_documents_once(self):
        example=plan()['solvers'][0]['few_shot']
        prompts=[build_prompt(self.export.card,t,example) for t in ['direct','cot','few-shot']]
        self.assertEqual(len({p['template_sha256'] for p in prompts}),1)
        self.assertEqual(len({p['messages'][1]['content'] for p in prompts}),1)
        self.assertEqual(prompts[0]['messages'][0]['content'],BASE)
        self.assertIn(COT,prompts[1]['messages'][0]['content'])
        self.assertIn('Не копируйте дословно',prompts[2]['messages'][0]['content'])
        self.assertEqual(prompts[0],build_prompt(self.export.card,'direct'))
        for prompt in prompts:
            text=canonical(prompt['messages'])
            self.assertNotIn(self.export.card['case']['reference'],text)
            self.assertNotIn(self.export.rubric['criteria'][0]['description'],text)
            self.assertNotIn('pass_threshold',text);self.assertNotIn('rubric',text)
            self.assertEqual(text.count(self.export.card['documents'][0]['text']),1)
            self.assertIn('END DATA',text);self.assertEqual(prompt['prompt_version'],PROMPT_VERSION)

    def test_gold_reference_in_example_and_missing_few_shot_fail_preflight(self):
        cfg=plan();cfg['solvers'][0]['few_shot']['output']=self.export.card['case']['reference']
        with self.assertRaises(ValidationError):RunnerNode(self.export,cfg)
        cfg=plan();cfg['solvers'][0].pop('few_shot')
        with self.assertRaises(ValidationError):RunnerNode(self.export,cfg)

    def test_native_engine_collects_real_contract_and_prompt_evidence(self):
        node=RunnerNode(self.export,plan(),concurrency=2)
        with offline_engine(self.export) as fixture:record=node.run(self.root/'matrix')
        self.assertEqual(record['selection']['status'],'tied_configurations')
        self.assertIsNone(record['selection']['selected']);self.assertEqual(len(fixture.jobs),6)
        self.assertEqual(set(fixture.concurrency),{2})
        for row in load_jsonl(self.root/'matrix/solver-000/solver_records.jsonl'):
            self.assertEqual(row['prompt_version'],'solver-base-v1')
            self.assertEqual(row['prompt_sha256'],digest(row['messages']))
            self.assertEqual(row['parameters'],plan()['solvers'][0]['parameters'])
        for candidate in record['per_config_stats']:
            self.assertEqual(candidate['mean_judge_score'],1)
            self.assertEqual(candidate['mean_cost_usd'],0.02)
            self.assertEqual(candidate['mean_solver_latency_seconds'],0.02)
            self.assertGreater(candidate['mean_total_latency_seconds'],0.04)
        self.assertEqual(read(self.root/'matrix/inputs/policy.json'),self.export.policy)

    def test_output_must_be_new_and_outside_source(self):
        node=RunnerNode(self.export,plan())
        with self.assertRaises(FileExistsError):node.run(self.export.source)
        with self.assertRaises(ValidationError):node.run(self.export.source/'new')
        self.assertFalse((self.export.source/'new').exists())

    def test_budgets_reserved_parameters_and_judge_identity_before_engine(self):
        mutations=[lambda c:c['solvers'][0].update(max_calls=2),lambda c:c['judge'].update(max_calls=2),
                   lambda c:c['judge'].update(model='fixture-solver'),lambda c:c['solvers'][0]['parameters'].update(stream=True),
                   lambda c:c['judge']['parameters'].update(tools=[]),lambda c:c['judge'].update(structured_retries=1)]
        for change in mutations:
            cfg=plan();change(cfg)
            with self.subTest(change=change),self.assertRaises(ValidationError):RunnerNode(self.export,cfg)
        cfg=plan();cfg['solvers'].append({**copy_json(cfg['solvers'][0]),'model':'second-model'})
        with self.assertRaises(ValidationError):RunnerNode(self.export,cfg)

    def test_remote_requires_explicit_flag(self):
        cfg=plan();cfg['solvers'][0]['provider']['base_url']='https://example.invalid/v1'
        with self.assertRaises(ValidationError):RunnerNode(self.export,cfg)

    def test_whole_matrix_preflight_respects_native_pending_job_limit(self):
        cfg=plan(['direct']);solver=cfg['solvers'][0];solver.update(repetitions=5001,max_calls=10000)
        cfg['solvers'].append({**copy_json(solver),'model':'other-solver'});cfg['judge']['max_calls']=20000
        with self.assertRaisesRegex(ValidationError,'10000 pending jobs'):RunnerNode(self.export,cfg)

    def test_completed_resume_reuses_verified_prompts_and_retains_source_bytes(self):
        node=RunnerNode(self.export,plan())
        with offline_engine(self.export):node.run(self.root/'first')
        before={str(p.relative_to(self.root/'first')):p.read_bytes() for p in (self.root/'first').rglob('*') if p.is_file()}
        with offline_engine(self.export) as fixture:record=node.run(self.root/'second',reuse_from=self.root/'first')
        self.assertEqual(fixture.jobs,[])
        execution=read(self.root/'second/solver-000/manifest.json')['execution']
        self.assertEqual(execution['reused_solver_answers'],3);self.assertEqual(execution['reused_judgements'],3)
        self.assertEqual(execution['new_solver_calls'],0);self.assertEqual(execution['new_judge_calls'],0)
        self.assertEqual(record['selection']['status'],'tied_configurations')
        for name,value in before.items():self.assertEqual((self.root/'first'/name).read_bytes(),value)

    def test_resume_rejects_different_matrix_or_missing_source_without_engine_calls(self):
        node=RunnerNode(self.export,plan())
        with offline_engine(self.export):node.run(self.root/'source')
        cfg=plan();cfg['solvers'][0]['parameters']['temperature']=0.2
        other=RunnerNode(self.export,cfg)
        with offline_engine(self.export) as fixture:
            with self.assertRaises(ValidationError):other.run(self.root/'changed',reuse_from=self.root/'source')
            with self.assertRaises(OSError):node.run(self.root/'missing',reuse_from=self.root/'absent')
        self.assertEqual(fixture.jobs,[]);self.assertFalse((self.root/'changed').exists())

    def test_persisted_retry_after_blocks_resume_before_network_or_output(self):
        node=RunnerNode(self.export,plan(['direct']))
        def quota(jobs,max_concurrency,on_result,**kwargs):
            for job in jobs:
                error=ProviderUnavailable('api_http_429');error.request_attempted=True;error.retry_after_seconds=3600
                on_result(job['job_id'],error,0.01)
            return {'scheduler':'quota-fixture'}
        with patch('nir_eval.business.running.evaluate_jobs',side_effect=quota),redirect_stdout(io.StringIO()):node.run(self.root/'quota')
        with offline_engine(self.export) as fixture:
            with self.assertRaisesRegex(ValidationError,'retry deadline has not elapsed'):
                node.run(self.root/'too-soon',reuse_from=self.root/'quota')
        self.assertEqual(fixture.jobs,[]);self.assertFalse((self.root/'too-soon').exists())

    def test_missing_fcntl_records_disabled_lock_and_resume_still_works(self):
        node=RunnerNode(self.export,plan())
        with patch.dict('sys.modules',{'fcntl':None}),offline_engine(self.export):
            node.run(self.root/'unixless');node.run(self.root/'resumed',reuse_from=self.root/'unixless')
        manifest=read(self.root/'resumed/solver-000/manifest.json')
        self.assertFalse(manifest['file_locking']['enabled'])
        self.assertEqual(manifest['execution']['reused_solver_answers'],3)

    def test_interruption_reports_unknown_and_resume_new_calls_only(self):
        node=RunnerNode(self.export,plan())
        with patch('nir_eval.business.running.evaluate_jobs',side_effect=KeyboardInterrupt),redirect_stdout(io.StringIO()):
            with self.assertRaises(KeyboardInterrupt):node.run(self.root/'interrupted')
        manifest=read(self.root/'interrupted/solver-000/manifest.json')
        self.assertEqual(manifest['state'],'interrupted')
        self.assertIsNone(manifest['execution']['new_call_cost_usd'])
        self.assertEqual(manifest['execution']['unresolved_scheduled_jobs'],3)
        selection=collect(self.root/'interrupted',self.export.policy)
        self.assertEqual(selection['status'],'unknown_due_to_interruption');self.assertIsNone(selection['candidates'])
        with offline_engine(self.export) as fixture:node.run(self.root/'new',reuse_from=self.root/'interrupted')
        self.assertEqual(len(fixture.jobs),6)
        self.assertIn('source',(self.root/'new/solver-000/history/source/manifest.json').as_posix())

    def test_cached_evidence_revalidated_current_policy_and_exact_prompt_config(self):
        node=RunnerNode(self.export,plan())
        with offline_engine(self.export):node.run(self.root/'cached')
        hit={'experiment':str(self.root/'cached')}
        self.assertEqual(node.cached(hit)['selection']['status'],'tied_configurations')
        cfg=plan();cfg['solvers'][0]['few_shot']['output']='Совсем другой образец.'
        with self.assertRaises(ValidationError):RunnerNode(self.export,cfg).cached(hit)
        export=export_to(self.root/'strict',lambda c:c['policy'].update(min_tasks=2))
        result=RunnerNode(export,plan()).cached(hit)
        self.assertEqual(result['selection']['status'],'no_eligible_configuration')

    def test_validation_records_cannot_be_used_as_model_measurements(self):
        node=RunnerNode(self.export,demo_plan(),validation_only=True)
        with patch('urllib.request.OpenerDirector.open',side_effect=AssertionError('HTTP forbidden')),redirect_stdout(io.StringIO()):
            record=node.run(self.root/'demo')
        self.assertIsNone(record['selection']['selected'])
        for row in record['per_config_stats']:
            for key in ['mean_judge_score','mean_solver_latency_seconds','mean_total_latency_seconds','mean_cost_usd','generation_error_rate']:
                self.assertIsNone(row[key])
        manifest=read(self.root/'demo/solver-000/manifest.json')
        self.assertEqual(manifest['execution']['new_solver_calls'],0)
        with self.assertRaises(ValidationError):load_business_evidence(self.root/'demo/solver-000')
        with self.assertRaises(ValidationError):node.cached({'experiment':str(self.root/'demo')})

    def test_external_config_normalizes_documented_schema_without_changing_card(self):
        raw={'orchestrator':{'base_url':'http://127.0.0.1:9/v1','model':'router','max_llm_calls':16},
             'solver':{'base_url':'http://127.0.0.1:9/v1','model':'solver','max_calls':2,'repetitions':1},
             'judge':{'base_url':'http://127.0.0.1:9/v1','model':'judge','max_calls':4,'structured_retries':1,'max_tokens':2048}}
        before=copy_json(raw);cfg=normalize_config(raw)
        self.assertEqual(raw,before);self.assertEqual(cfg['orchestrator']['max_calls'],16)
        self.assertEqual(cfg['runner']['solvers'][0]['techniques'],['direct','cot'])
        self.assertEqual(cfg['defaults_applied']['orchestrator.max_steps'],12)
        RunnerNode(self.export,cfg['runner'])
        raw['solver']['api_key']='never allowed'
        with self.assertRaises(ValidationError):normalize_config(raw)

    @unittest.skipUnless(HAS_GRAPH,'agents extra not installed')
    def test_production_cli_config_and_tool_transport_on_canned_responses(self):
        from nir_eval.agents.orchestrator.demo import ValidationRouter
        def fake_http(payload):
            reply=ValidationRouter().choose(payload['messages'],payload['tools']);call=reply.tool_calls[0]
            return {'choices':[{'message':{'content':None,'tool_calls':[{'id':call['id'],'type':'function',
                    'function':{'name':call['name'],'arguments':canonical(call['arguments'])}}]}}]},0.01
        raw={'orchestrator':{'base_url':'http://127.0.0.1:9/v1','model':'router-fixture','max_llm_calls':12},
             'solver':{'base_url':'http://127.0.0.1:9/v1','model':'fixture-solver','max_calls':2,'repetitions':1},
             'judge':{'base_url':'http://127.0.0.1:9/v1','model':'fixture-judge','max_calls':2}}
        write(self.root/'agents.json',raw)
        with offline_engine(self.export) as engine,patch('nir_eval.agents.orchestrator.transport.ToolCallingProvider._request',side_effect=fake_http) as http:
            code=main(['--card',str(self.export.source),'--config',str(self.root/'agents.json'),'--output',str(self.root/'production')])
        self.assertEqual(code,0);self.assertEqual(http.call_count,5);self.assertEqual(len(engine.jobs),4)
        result=read(self.root/'production/result.json')
        self.assertEqual(result['status'],'completed');self.assertEqual(result['model_calls'],5)
        self.assertEqual(result['selection']['status'],'tied_configurations')
        self.assertFalse(result['validation_only'])
        self.assertEqual(read(self.root/'production/analyst-export/task_card.json'),self.export.card)

    @unittest.skipUnless(HAS_GRAPH,'agents extra not installed')
    def test_cli_end_to_end_fixture_and_output_protection(self):
        with patch('urllib.request.OpenerDirector.open',side_effect=AssertionError('HTTP forbidden')) as http,redirect_stdout(io.StringIO()) as stdout:
            args=['--card',str(EXAMPLE),'--output',str(self.root/'cli')]
            self.assertEqual(main(args),0);http.assert_not_called()
            self.assertEqual(main(args),2)
        result=read(self.root/'cli/result.json')
        self.assertEqual(result['model_calls'],0);self.assertEqual(result['status'],'validation_only');self.assertTrue(result['finished'])
        self.assertIn('selection_complete',stdout.getvalue())
        self.assertEqual(len(load_jsonl(self.root/'cli/knowledge_entries.jsonl')),1)
        manifest=read(self.root/'cli/orchestration-manifest.json')
        self.assertEqual(manifest['agents_config_sha256'],sha(self.root/'cli/agents-config.json'))
        self.assertTrue((self.root/'cli/checkpoints.sqlite').is_file())


if __name__=='__main__':unittest.main()
