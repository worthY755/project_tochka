"""Synthetic v2 retrieval, citation and immutable-resume checks; no paid services."""
from contextlib import contextmanager,redirect_stdout
import io
import json
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch
from agents_fixture import export_to,plan,offline_engine
from nir_eval.agents.common import copy_json,read,sha
from nir_eval.agents.rag.chunks import chunk_document,estimated_tokens,text_sha,TOKEN_BASIS
from nir_eval.agents.rag.pipeline import Preparation,settings,library
from nir_eval.agents.rag.ranking import bm25,rrf
from nir_eval.agents.rag.embeddings import EmbeddingProvider,EmbeddingCache
from nir_eval.agents.rag.citations import check
from nir_eval.agents.runner.node import RunnerNode
from nir_eval.agents.runner.prompt_builder import build_prompt,technique_block
from nir_eval.business.schema import ValidationError,load_jsonl,canonical
from nir_eval.providers import ProviderUnavailable


def rag_plan(techniques=None):
    value=plan(techniques or ['direct','rag-direct','rag-cot'])
    value['rag']={'threshold_tokens':100,'chunk_tokens':80,'overlap_fraction':.15,'top_k':2,'max_context_tokens':450}
    return value


def long_docs(card):
    card['documents']=[{'name':'Условия','text':'# Доставка\n\n'+('Доставка только по согласованию.\n\n'*35)},
                       {'name':'Кратко','text':'Не обещайте точный срок.'}]


@contextmanager
def embedding_server():
    calls=[]
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args):pass
        def do_POST(self):
            value=json.loads(self.rfile.read(int(self.headers['Content-Length'])).decode('utf-8'));calls.append((self.path,value))
            vectors=[{'index':i,'embedding':[1.,float('доставка' in text.lower()),float('каталог' in text.lower())]} for i,text in enumerate(value['input'])]
            body=json.dumps({'data':vectors,'model':'fixture-embeddings','usage':{'prompt_tokens':5,'total_tokens':5}},ensure_ascii=False).encode('utf-8')
            self.send_response(200);self.send_header('Content-Length',str(len(body)));self.end_headers();self.wfile.write(body)
    server=ThreadingHTTPServer(('127.0.0.1',0),Handler);thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
    try:yield f'http://127.0.0.1:{server.server_port}/v1',calls
    finally:server.shutdown();server.server_close();thread.join()


class RAGTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup);self.root=Path(self.temp.name)
        self.export=export_to(self.root/'export',long_docs)
    def test_chunks_have_exact_hash_spans_and_overlap_and_explicit_estimate(self):
        doc=self.export.card['documents'][0];chunks=chunk_document(doc,0,window_tokens=80)
        self.assertIn('estimate',TOKEN_BASIS);self.assertEqual(estimated_tokens('тест'),2);self.assertGreater(len(chunks),2)
        for chunk in chunks:
            self.assertEqual(chunk['text'],doc['text'][chunk['span']['start']:chunk['span']['end']])
            self.assertEqual(chunk['sha256'],text_sha(chunk['text']));self.assertEqual(chunk['section'],'Доставка')
            self.assertLessEqual(chunk['estimated_tokens'],80)
        for previous,current in zip(chunks,chunks[1:]):self.assertLess(current['span']['start'],previous['span']['end'])
        self.assertEqual(chunks,chunk_document(doc,0,window_tokens=80))
    def test_lexical_mixed_context_budget_manifest_and_short_compatibility(self):
        result=Preparation(self.export.card,rag_plan(),self.root/'retrieval').run()
        self.assertEqual([d['rag_used'] for d in result['documents']],[True,False])
        self.assertEqual(result['rag']['retrieval_method'],'lexical_only');self.assertEqual(result['rag']['calls'],0)
        self.assertLessEqual(result['rag']['context_tokens_estimate'],450)
        self.assertIn('[источник #',canonical(result['profiles'][0]['documents']))
        short=copy_json(self.export.card);short['documents']=[short['documents'][1]]
        saved=Preparation(short,rag_plan(),self.root/'short').run()['profiles'][0]
        self.assertFalse(saved['rag_used'])
        for t in ['direct','cot']:
            self.assertEqual(build_prompt(short,t)['messages'],build_prompt(short,'rag-'+t,documents=saved['documents'],rag_used=False)['messages'])
    def test_bm25_rrf_ties_and_no_overlap_are_deterministic(self):
        self.assertEqual(bm25('каталог',{'b':'каталог','a':'каталог'})[0][0],'a')
        self.assertEqual(rrf([['b','a'],['a','b']])[0][0],'a')
        with self.assertRaises(ValidationError):rrf([['a','a']])
    def test_local_embedding_transport_hybrid_cache_version_and_separate_budget(self):
        with embedding_server() as (url,calls):
            profile={'provider':{'type':'openai-compatible','base_url':url},'model':'fixture','model_version':'v1','max_calls':20}
            cfg=rag_plan();cfg['rag'].update(embeddings=profile,cache_dir=str(self.root/'cache'))
            first=Preparation(self.export.card,cfg,self.root/'one').run();count=len(calls)
            self.assertGreater(count,0);self.assertEqual(first['rag']['calls'],count);self.assertEqual(first['rag']['retrieval_method'],'hybrid')
            second=Preparation(self.export.card,cfg,self.root/'two').run()
            self.assertEqual(second['rag']['calls'],0);self.assertEqual(len(calls),count)
            self.assertEqual(first['profiles'],second['profiles']);self.assertTrue(all(path=='/v1/embeddings' for path,_ in calls))
            profile['model_version']='v2'
            Preparation(self.export.card,cfg,self.root/'three').run();self.assertGreater(len(calls),count)
            provider=EmbeddingProvider({**profile,'max_calls':1})
            provider.embed(['test'])
            with self.assertRaises(ProviderUnavailable):provider.embed(['other'])
            self.assertEqual(provider.calls,1)
    def test_cache_integrity_dimensions_and_portable_lock(self):
        with embedding_server() as (url,calls):
            cfg={'provider':{'type':'openai-compatible','base_url':url},'model':'fixture','model_version':'v1','max_calls':3}
            with patch.dict('sys.modules',{'fcntl':None}):EmbeddingCache(self.root/'cache',EmbeddingProvider(cfg)).vectors(['текст'])
            file=self.root/'cache/embeddings.jsonl';file.write_text(file.read_text(encoding='utf-8').replace('rag-embedding-v1','changed'),encoding='utf-8')
            with self.assertRaises(ValidationError):EmbeddingCache(self.root/'cache',EmbeddingProvider(cfg)).vectors(['текст'])
            self.assertEqual(len(calls),1)
    def test_impossible_context_fails_before_embedding_calls(self):
        cfg=rag_plan();cfg['rag']['max_context_tokens']=1
        with patch.object(Preparation,'rank',side_effect=AssertionError('Should fail before retrieval')):
            with self.assertRaises(ValidationError):Preparation(self.export.card,cfg,self.root/'bad').run()
    def test_few_shot_nearest_explicit_and_no_gold_leakage(self):
        path=self.root/'examples.jsonl';examples=[{'input':'совершенно иное','output':'Иной стиль.'},{'input':self.export.card['case']['task'],'output':'Уточните, пожалуйста, условия.','tag':'near'}]
        path.write_text(''.join(canonical(x)+'\n' for x in examples),encoding='utf-8')
        cfg=rag_plan(['few-shot']);cfg['solvers'][0]['few_shot_examples']=str(path)
        node=RunnerNode(self.export,cfg)
        with offline_engine(self.export):node.run(self.root/'matrix')
        profile=node.prepared['profiles'][0];self.assertEqual(profile['few_shot_source'],'retrieved');self.assertEqual(profile['few_shot_tag'],'near');self.assertGreater(profile['few_shot_similarity'],0)
        self.assertNotIn(self.export.card['case']['reference'],canonical(load_jsonl(self.root/'matrix/solver-000/solver_records.jsonl')[0]['messages']))
        del cfg['solvers'][0]['few_shot_examples']
        explicit=Preparation(self.export.card,cfg,self.root/'explicit').run()['profiles'][0]
        self.assertEqual(explicit['few_shot_source'],'explicit')
        with offline_engine(self.export):RunnerNode(self.export,plan(['few-shot'])).run(self.root/'legacy-explicit')
        self.assertEqual(read(self.root/'legacy-explicit/experiment-manifest.json')['configurations'][0]['few_shot_source'],'explicit')
        examples[0]['output']=self.export.card['case']['reference'];path.write_text(''.join(canonical(x)+'\n' for x in examples),encoding='utf-8')
        cfg['solvers'][0]['few_shot_examples']=str(path)
        with self.assertRaises(ValidationError):RunnerNode(self.export,cfg)
    def test_tot_one_slot_parameters_and_shared_base(self):
        cfg=rag_plan(['tot']);cfg['solvers'][0]['tot']={'branches':3,'max_tokens':512}
        node=RunnerNode(self.export,cfg)
        with offline_engine(self.export) as fixture:node.run(self.root/'tot')
        self.assertEqual(len(fixture.jobs),2);self.assertTrue(read(self.root/'tot/experiment-manifest.json')['configurations'][0]['expensive'])
        record=load_jsonl(self.root/'tot/solver-000/solver_records.jsonl')[0];self.assertEqual(record['parameters']['max_tokens'],512)
        self.assertEqual(build_prompt(self.export.card,'direct')['template_sha256'],build_prompt(self.export.card,'tot',tot=cfg['solvers'][0]['tot'])['template_sha256'])
        for branches in [1,4,True]:
            with self.assertRaises(ValidationError):technique_block('tot',tot={'branches':branches,'max_tokens':128})
    def test_citation_diagnostics_are_literal_and_do_not_change_judge_scores(self):
        chunks=[{'chunk_id':'a','text':'Доставка по согласованию.'}]
        self.assertEqual(check('«Доставка по согласованию.» [источник #a]',chunks)['status'],'passed')
        for text,code in [('Без ссылки','missing_citations'),('«Иное» [источник #a]','quote_not_in_source'),('Текст [источник #a]','citation_without_literal_quote'),('«Доставка» [источник #b]','unknown_or_unseen_source')]:
            self.assertIn(code,check(text,chunks)['errors'])
        node=RunnerNode(self.export,rag_plan())
        with offline_engine(self.export):record=node.run(self.root/'matrix')
        self.assertEqual(read(self.root/'matrix/experiment-manifest.json')['citation_diagnostics']['failed'],2)
        self.assertTrue(all(c['mean_judge_score']==1 for c in record['per_config_stats']))
    def test_resume_reuses_retrieval_and_sealed_answers_without_new_calls(self):
        node=RunnerNode(self.export,rag_plan())
        with offline_engine(self.export):node.run(self.root/'first')
        before={str(p.relative_to(self.root/'first')):p.read_bytes() for p in (self.root/'first').rglob('*') if p.is_file()}
        with patch.object(Preparation,'run',side_effect=AssertionError('No new retrieval')),offline_engine(self.export) as fixture:
            node.run(self.root/'second',reuse_from=self.root/'first')
        self.assertEqual(fixture.jobs,[]);self.assertEqual(node.prepared['rag']['calls'],0);self.assertTrue(node.prepared['rag']['reused_preparation'])
        for name,value in before.items():self.assertEqual((self.root/'first'/name).read_bytes(),value)
        (self.root/'first/retrieval/prepared.json').write_text('{}',encoding='utf-8')
        with self.assertRaises(ValidationError):node.run(self.root/'tampered',reuse_from=self.root/'first')
        self.assertFalse((self.root/'tampered').exists())
    def test_interrupted_engine_resume_retains_prepared_context(self):
        node=RunnerNode(self.export,rag_plan())
        with patch('nir_eval.business.running.evaluate_jobs',side_effect=KeyboardInterrupt),redirect_stdout(io.StringIO()):
            with self.assertRaises(KeyboardInterrupt):node.run(self.root/'interrupted')
        with patch.object(Preparation,'run',side_effect=AssertionError('No retrieval on resume')),offline_engine(self.export) as fixture:
            node.run(self.root/'resumed',reuse_from=self.root/'interrupted')
        self.assertEqual(len(fixture.jobs),6)

    def test_external_config_relative_paths_and_embedding_preflight(self):
        from nir_eval.agents.config import normalize_config
        raw={'orchestrator':{'base_url':'http://127.0.0.1:9/v1','model':'router','max_llm_calls':12},
             'solver':{'base_url':'http://127.0.0.1:9/v1','model':'solver','max_calls':2,'repetitions':1,'techniques':['rag-direct','few-shot'],'few_shot_examples':'examples.jsonl'},
             'judge':{'base_url':'http://127.0.0.1:9/v1','model':'judge','max_calls':2},'rag':{'max_context_tokens':1000,'cache_dir':'cache'}}
        before=copy_json(raw);cfg=normalize_config(raw,base=self.root)
        self.assertEqual(raw,before);self.assertEqual(cfg['runner']['rag']['cache_dir'],str(self.root/'cache'))
        self.assertEqual(cfg['runner']['solvers'][0]['few_shot_examples'],str(self.root/'examples.jsonl'))
        self.assertEqual(cfg['defaults_applied']['rag.threshold_tokens'],4000)
        bad=rag_plan();bad['rag']['embeddings']={'provider':{'type':'openai-compatible','base_url':'https://example.invalid/v1'},'model':'embedding','model_version':'v1','max_calls':2}
        with patch('urllib.request.OpenerDirector.open',side_effect=AssertionError('No preflight network')):
            with self.assertRaises(ValidationError):RunnerNode(self.export,bad)
    def test_failed_embedding_attempt_is_journaled_and_separate_from_solver_budget(self):
        cfg=rag_plan();cfg['rag']['embeddings']={'provider':{'type':'openai-compatible','base_url':'http://127.0.0.1:9/v1'},'model':'embedding','model_version':'v1','max_calls':2}
        error=ProviderUnavailable('fixture_error');error.request_attempted=True
        node=RunnerNode(self.export,cfg)
        with patch('nir_eval.agents.rag.embeddings.EmbeddingProvider._request',side_effect=error):
            with self.assertRaises(ProviderUnavailable):node.run(self.root/'failed')
        manifest=read(self.root/'failed/experiment-manifest.json');self.assertEqual(manifest['phase'],'retrieval');self.assertEqual(manifest['rag']['calls'],1)
        self.assertFalse((self.root/'failed/solver-000').exists())
        events=load_jsonl(self.root/'failed/retrieval/embedding_calls.jsonl')
        self.assertEqual([e['status'] for e in events],['pending','provider_error']);self.assertIsNone(events[-1]['cost_usd'])
    def test_shared_cache_cannot_mutate_export_or_resume_source(self):
        cfg=rag_plan();cfg['rag']['cache_dir']=str(self.export.source/'cache')
        with self.assertRaises(ValidationError):RunnerNode(self.export,cfg).run(self.root/'bad-cache')
        self.assertFalse((self.root/'bad-cache').exists());self.assertFalse((self.export.source/'cache').exists())


if __name__=='__main__':unittest.main()
