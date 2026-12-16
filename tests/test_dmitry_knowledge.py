"""Synthetic, offline retrieval/record/recommendation tests; no benchmark claims."""
from datetime import datetime,timezone,timedelta
import io
from pathlib import Path
import tempfile
import unittest
from contextlib import redirect_stdout,redirect_stderr
from unittest.mock import patch

from test_dmitry_selector import fixture
from examples.dmitry_selector.knowledge_demo import export_card
from nir_eval.agents.runner.card_adapter import load_export
from nir_eval.agents.common import copy_json,read,write
from nir_eval.model_selector.knowledge import KnowledgeBase,make_entry,reference
from nir_eval.model_selector.retrieval import bm25,rrf,cosine,key_text
from nir_eval.model_selector._files import rows
from nir_eval.model_selector.embeddings import EmbeddingCache
from nir_eval.model_selector.__main__ import main
from nir_eval.business.schema import ValidationError,digest,canonical


class FakeEmbedding:
    def __init__(self,version='fixture-v1'):
        self.identity={'model':'synthetic-embedding-not-a-model','model_version':version,'endpoint_sha256':'a'*64}
        self.calls=0
    def embed(self,texts):
        self.calls+=1
        return {'vectors':[[0,1] if 'pulsar' in text else [1,0] for text in texts],
                'reported_model':'synthetic-embedding-not-a-model'}


class RetrievalMathTests(unittest.TestCase):
    def test_bm25_relevance_ties_and_no_match(self):
        docs={'b':'alpha alpha beta','a':'alpha alpha beta','c':'orbital'}
        result=bm25('ALPHA',docs)
        self.assertEqual([x[0] for x in result],['a','b'])
        self.assertGreater(result[0][1],0)
        self.assertEqual(bm25('no-overlap',docs),[])
        self.assertEqual(result,bm25('ALPHA',dict(reversed(list(docs.items())))))

    def test_rrf_uses_rank_fusion_not_score_addition(self):
        result=rrf([['a','b'],['b','c']],k=60)
        self.assertEqual(result[0][0],'b');self.assertAlmostEqual(result[0][1],1/62+1/61)
        with self.assertRaises(ValidationError):rrf([['a','a']])

    def test_cosine_dimensions_zero_nonfinite_and_extreme_floats(self):
        self.assertAlmostEqual(cosine([1e308,1e308],[1e-308,1e-308]),1)
        self.assertEqual(cosine([1,0],[0,1]),0)
        for left,right in [([0,0],[1,1]),([1],[1,2]),([float('nan')],[1]),([True],[1])]:
            with self.assertRaises(ValidationError):cosine(left,right)


class KnowledgeTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup);self.root=Path(self.temp.name)
        self.exp=fixture.make_fixture(self.root/'experiment');self.card=export_card(self.root/'card',self.exp)
        self.export=load_export(self.card);self.entry=make_entry(self.card,self.exp,allow_synthetic=True)
        self.kb=KnowledgeBase(self.root/'knowledge',threshold=.8,allow_synthetic=True)
        self.network=patch('urllib.request.OpenerDirector.open',side_effect=AssertionError('Network forbidden'));self.network.start();self.addCleanup(self.network.stop)

    def test_record_append_fsync_idempotence_and_source_immutable(self):
        before={str(p.relative_to(self.exp)):p.read_bytes() for p in self.exp.rglob('*') if p.is_file()}
        with patch('nir_eval.model_selector._files.os.fsync',wraps=__import__('os').fsync) as sync:self.kb.record(self.entry)
        path=self.root/'knowledge/knowledge_entries.jsonl';saved=path.read_bytes()
        self.kb.record(self.entry);self.assertEqual(saved,path.read_bytes());self.assertGreater(sync.call_count,0)
        other=fixture.make_fixture(self.root/'other',mode='unknown')
        self.kb.record(make_entry(self.card,other,allow_synthetic=True));self.assertTrue(path.read_bytes().startswith(saved))
        self.assertEqual(len(rows(path)),2)  # root manifests can match while verdicts differ.
        for name,value in before.items():self.assertEqual((self.exp/name).read_bytes(),value)

    def test_cannot_record_without_completed_actual_selection(self):
        for edit in [lambda e:e['provenance'].pop('selection_sha256'),lambda e:e['provenance'].update(selection_sha256='0'*64),
                     lambda e:e.update(winner={'model':'invented','configuration':'x'}),lambda e:e.update(coverage=0.1),
                     lambda e:e['per_config_stats'][0].update(mean_judge_score=0),lambda e:e.update(schema_version='future'),lambda e:e['provenance'].update(experiment={'bad':True})]:
            entry=copy_json(self.entry);edit(entry)
            with self.subTest(edit=edit),self.assertRaises(ValidationError):self.kb.record(entry)
        self.assertFalse((self.root/'knowledge/knowledge_entries.jsonl').exists())

    def test_changed_card_key_reference_or_confirmation_cannot_poison_store(self):
        for edit in [lambda e:e['similarity_key'].update(task='fake'),lambda e:e['provenance']['card_snapshot']['case'].update(task='fake'),
                     lambda e:e['provenance']['confirmation'].update(card_sha256='0'*64),lambda e:e.update(process_name='fake')]:
            entry=copy_json(self.entry);edit(entry)
            with self.assertRaises(ValidationError):self.kb.record(entry)

    def test_synthetic_sources_and_validation_only_are_rejected_in_normal_mode(self):
        with self.assertRaises(ValidationError):KnowledgeBase(self.root/'normal',threshold=.8).record(self.entry)
        entry=copy_json(self.entry);entry['provenance']['validation_only']=True
        with self.assertRaises(ValidationError):self.kb.record(entry)

    def test_lexical_hit_and_unrelated_miss_with_unambiguous_metadata(self):
        self.kb.record(self.entry)
        query=export_card(self.root/'query',self.exp,query=True)
        result=self.kb.search_and_recommend(query)
        self.assertEqual(result['knowledge']['retrieval_method'],'lexical_only');self.assertFalse(result['knowledge']['calibrated'])
        self.assertEqual(result['knowledge']['score_type'],'bm25');self.assertIsNone(result['knowledge']['embedding_model'])
        self.assertEqual(result['analysis']['recommendation']['model'],'fixture-balanced')
        self.assertIn('ТЕСТОВЫЕ ДАННЫЕ',result['analysis']['explanation'])
        unrelated=export_card(self.root/'unrelated',self.exp,unrelated=True)
        miss=self.kb.search_and_recommend(unrelated)
        self.assertEqual(miss['knowledge'],{'reason':'below_threshold'});self.assertIsNone(miss['analysis'])

    def test_current_policy_reselects_instead_of_reusing_previous_winner(self):
        self.kb.record(self.entry)
        card=copy_json(self.export.card);card['policy'].update(max_mean_solver_latency_seconds=None,max_mean_cost_usd=None)
        # Reconfirm only in the synthetic test export; production uses the analyst CLI.
        for name,value in [('task_card.json',card),('policy.json',card['policy']),('confirmation.json',{'card_sha256':digest(card),'confirmed_at_utc':'2026-12-15T00:00:00+00:00'})]:write(self.card/name,value)
        result=self.kb.search_and_recommend(self.card)
        self.assertEqual(result['analysis']['recommendation']['model'],'fixture-expensive')
        self.assertEqual(result['analysis']['selection']['policy'],card['policy'])

    def test_changed_rubric_cannot_borrow_old_grades(self):
        self.kb.record(self.entry)
        ref=reference(self.export);ref['similarity_key']['criteria'][0]['description']='Совсем другой критерий.'
        self.assertNotEqual(digest(ref['similarity_key']),digest(self.entry['similarity_key']))
        card=copy_json(self.export.card);card['rubric']['pass_threshold']=.9
        for name,value in [('task_card.json',card),('rubrics.jsonl',card['rubric']),('confirmation.json',{'card_sha256':digest(card),'confirmed_at_utc':'2026-12-15T00:00:00+00:00'})]:write(self.card/name,value)
        result=self.kb.search_and_recommend(self.card)
        self.assertEqual(result['reason'],'rubric_requires_new_measurements');self.assertIsNone(result['analysis'])

    def test_explicit_threshold_and_process_role_scope(self):
        with self.assertRaises(ValidationError):KnowledgeBase(self.root/'bad',threshold=None)
        with self.assertRaises(ValidationError):KnowledgeBase(self.root/'bad',threshold=True)
        self.kb.record(self.entry)
        ref=reference(self.export);ref['process']['name']='Другой процесс'
        self.assertIn('reason',self.kb.search(ref))
        ref=reference(self.export);ref['similarity_key']['role']='judge'
        self.assertIn('reason',self.kb.search(ref))
        invalid=reference(self.export);invalid['case_ids']=None
        with self.assertRaises(ValidationError):self.kb.search(invalid)
        strict=KnowledgeBase(self.kb.root,threshold=10000,allow_synthetic=True)
        self.assertEqual(strict.search(reference(self.export)),{'reason':'below_threshold'})

    def test_age_limit_null_unknown_version_and_corrupted_or_incomplete_rows(self):
        self.kb.record(self.entry)
        stored=rows(self.kb.root/'knowledge_entries.jsonl')[0]
        at=datetime.fromisoformat(stored['recorded_at_utc'])+timedelta(seconds=30)
        expired=KnowledgeBase(self.kb.root,threshold=.8,max_age_seconds=5,allow_synthetic=True,clock=lambda:at)
        self.assertIn('reason',expired.search(reference(self.export)))
        unlimited=KnowledgeBase(self.kb.root,threshold=.8,max_age_seconds=None,allow_synthetic=True,clock=lambda:at)
        self.assertEqual(unlimited.search(reference(self.export))['freshness']['age_seconds'],30)
        path=self.kb.root/'knowledge_entries.jsonl';stored['schema_version']='future';path.write_text(canonical(stored)+'\n')
        with self.assertRaises(ValidationError):self.kb.search(reference(self.export))
        path.write_text('{')
        with self.assertRaises(ValidationError):self.kb.search(reference(self.export))

    def test_changed_source_is_a_miss_and_never_uses_unverified_metrics(self):
        self.kb.record(self.entry);(self.exp/'solver-a/records.jsonl').write_text('{}\n')
        self.assertEqual(self.kb.search(reference(self.export)),{'reason':'no_verified_fresh_entries'})

    def test_incomplete_coverage_is_visible(self):
        unknown=fixture.make_fixture(self.root/'unknown',mode='unknown')
        self.kb.record(make_entry(self.card,unknown,allow_synthetic=True))
        hit=self.kb.search(reference(self.export))
        self.assertTrue(hit['incomplete_coverage'])
        self.assertEqual([r['judge_coverage'] for r in hit['coverage_details']],[0,1])

    def test_hybrid_dense_rrf_and_append_only_cache_reuse_versioned(self):
        self.kb.record(self.entry);provider=FakeEmbedding()
        kb=KnowledgeBase(self.kb.root,threshold=.8,embedding_provider=provider,allow_synthetic=True)
        hit=kb.search(reference(self.export));calls=provider.calls
        self.assertEqual(hit['retrieval_method'],'hybrid');self.assertEqual(hit['score_type'],'cosine')
        self.assertAlmostEqual(hit['similarity'],1);self.assertIsNotNone(hit['rrf_score'])
        self.assertEqual(hit['embedding_model']['model_version'],'fixture-v1')
        cache=self.kb.root/'embeddings.jsonl';before=cache.read_bytes()
        kb.search(reference(self.export));self.assertEqual(provider.calls,calls);self.assertEqual(cache.read_bytes(),before)
        other=FakeEmbedding('fixture-v2');KnowledgeBase(self.kb.root,threshold=.8,embedding_provider=other,allow_synthetic=True).search(reference(self.export))
        self.assertGreater(other.calls,0);self.assertTrue(cache.read_bytes().startswith(before))
        self.assertFalse(hit['calibrated'])

    def test_expiry_during_embedding_call_does_not_return_stale_hit(self):
        self.kb.record(self.entry)
        stamp=datetime.fromisoformat(self.entry['recorded_at_utc']);clock=[stamp+timedelta(seconds=1)]
        provider=FakeEmbedding();original=provider.embed
        def delayed(texts):
            clock[0]=stamp+timedelta(seconds=10)
            return original(texts)
        provider.embed=delayed
        kb=KnowledgeBase(self.kb.root,threshold=.8,embedding_provider=provider,max_age_seconds=5,allow_synthetic=True,clock=lambda:clock[0])
        self.assertEqual(kb.search(reference(self.export)),{'reason':'no_verified_fresh_entries'})

    def test_cache_vector_tampering_is_rejected(self):
        cache=EmbeddingCache(self.kb.root,FakeEmbedding());cache.vectors(['hello'])
        path=self.kb.root/'embeddings.jsonl';value=rows(path)[0];value['vector']=[0,1];path.write_text(canonical(value)+'\n')
        with self.assertRaises(ValidationError):cache.vectors(['hello'])

    def test_configured_embedding_failure_never_silently_uses_cosine_threshold_as_bm25(self):
        from nir_eval.providers import ProviderUnavailable
        self.kb.record(self.entry);provider=FakeEmbedding();provider.embed=lambda texts:(_ for _ in ()).throw(ProviderUnavailable('api_http_429'))
        kb=KnowledgeBase(self.kb.root,threshold=.8,embedding_provider=provider,allow_synthetic=True)
        self.assertEqual(kb.search(reference(self.export)),{'reason':'embeddings_unavailable'})

    def test_cross_platform_record_search_no_fcntl(self):
        with patch.dict('sys.modules',{'fcntl':None}):self.kb.record(self.entry);result=self.kb.search_and_recommend(self.card)
        self.assertIsNotNone(result['analysis']['recommendation'])
        row=rows(self.kb.root/'knowledge_entries.jsonl')[0]
        self.assertEqual(row['provenance']['storage_locking'],'thread-only-no-process-lock')

    def test_cli_record_search_no_overwrite_and_legacy_mode_preserved(self):
        with self.assertRaises(ValidationError):KnowledgeBase(self.exp/'knowledge',threshold=.8)
        self.assertFalse((self.exp/'knowledge').exists())
        root=self.root/'cli-knowledge'
        with redirect_stdout(io.StringIO()),redirect_stderr(io.StringIO()):
            self.assertEqual(main(['--record-from',str(self.exp),'--card',str(self.card),'--knowledge',str(root),'--threshold','.8','--allow-synthetic']),0)
            args=['--card',str(self.card),'--knowledge',str(root),'--threshold','.8','--allow-synthetic','--output',str(self.root/'report')]
            self.assertEqual(main(args),0);before=(self.root/'report/result.json').read_bytes()
            self.assertEqual(main(args),2);self.assertEqual(before,(self.root/'report/result.json').read_bytes())
        result=read(self.root/'report/result.json');self.assertEqual(result['knowledge']['retrieval_method'],'lexical_only')
        self.assertEqual(read(self.root/'report/manifest.json')['embedding_calls'],0)

    def test_cli_requires_explicit_threshold_and_valid_card_before_api(self):
        with redirect_stderr(io.StringIO()),patch('nir_eval.model_selector.knowledge_cli.EmbeddingProvider') as provider:
            self.assertEqual(main(['--card',str(self.card),'--knowledge',str(self.root/'never'),'--output',str(self.root/'never-output')]),2)
            provider.assert_not_called()
        self.assertFalse((self.root/'never-output').exists())


if __name__=='__main__':unittest.main()
