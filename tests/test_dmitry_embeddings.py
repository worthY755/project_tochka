"""Bounded embedding transport: mocked failures and a canned localhost HTTP server."""
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from threading import Thread
from email.message import Message
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock,patch
import urllib.error

from nir_eval.model_selector.embeddings import EmbeddingProvider,EmbeddingCache
from nir_eval.model_selector._files import rows
from nir_eval.business.schema import ValidationError
from nir_eval.providers import ProviderError,ProviderUnavailable
from nir_eval.native_backend import MAX_RESPONSE_BYTES,_COOLDOWNS


@contextmanager
def server():
    seen=[]
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args):pass
        def do_POST(self):
            value=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            seen.append((self.path,value,self.headers.get('Authorization')))
            result={'data':[{'index':i,'embedding':[1.,float(i+1)]} for i in reversed(range(len(value['input'])))],
                    'model':'fixture-reported-embedding','usage':{'prompt_tokens':5,'total_tokens':5}}
            body=json.dumps(result).encode();self.send_response(200);self.send_header('Content-Length',str(len(body)));self.end_headers();self.wfile.write(body)
    http=ThreadingHTTPServer(('127.0.0.1',0),Handler);thread=Thread(target=http.serve_forever,daemon=True);thread.start()
    try:yield f'http://127.0.0.1:{http.server_port}/v1',seen
    finally:http.shutdown();http.server_close();thread.join()


class EmbeddingTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.root=Path(self.tmp.name)
        self.config={'provider':{'type':'openai-compatible','base_url':'http://127.0.0.1:9/selector-test/v1','api_key_env':'DMITRY_TEST_KEY'},
                     'model':'fixture-embedding','model_version':'fixture-revision','max_calls':10}
        self.env=patch.dict(os.environ,{'DMITRY_TEST_KEY':'FIXTURE-KEY-NOT-REAL'});self.env.start();self.addCleanup(self.env.stop)
        _COOLDOWNS.clear();self.addCleanup(_COOLDOWNS.clear)
    def provider(self,**kwargs):return EmbeddingProvider(self.config,journal=self.root/'calls.jsonl',**kwargs)
    def mock_response(self,p,data):
        p.opener=Mock();p.opener.open.return_value=io.BytesIO(data if isinstance(data,bytes) else json.dumps(data).encode())

    def test_real_localhost_endpoint_order_usage_unknown_price(self):
        with server() as (base,seen):
            self.config['provider']['base_url']=base;p=self.provider();result=p.embed(['alpha','beta'])
        self.assertEqual(result['vectors'],[[1,1],[1,2]])
        self.assertEqual(seen[0][0],'/v1/embeddings');self.assertEqual(seen[0][1]['encoding_format'],'float')
        self.assertEqual(seen[0][2],'Bearer FIXTURE-KEY-NOT-REAL')
        events=rows(self.root/'calls.jsonl');self.assertEqual(len(events),2);self.assertEqual(events[0]['status'],'pending')
        self.assertEqual(events[1]['usage']['total_tokens'],5);self.assertIsNone(events[1]['cost_usd'])
        self.assertNotIn('alpha',json.dumps(events));self.assertNotIn('FIXTURE-KEY-NOT-REAL',json.dumps(events))

    def test_cache_hash_reuses_text_across_batches_and_new_model_version_separates(self):
        with server() as (base,seen):
            self.config['provider']['base_url']=base;p=self.provider();cache=EmbeddingCache(self.root/'cache',p)
            first=cache.vectors(['alpha','beta','alpha']);count=len(seen);saved=(self.root/'cache/embeddings.jsonl').read_bytes()
            self.assertEqual(first[0],first[2]);cache.vectors(['beta','alpha'])
            self.assertEqual(len(seen),count);self.assertEqual((self.root/'cache/embeddings.jsonl').read_bytes(),saved)
            self.config['model_version']='new-revision';EmbeddingCache(self.root/'cache',self.provider()).vectors(['alpha'])
            self.assertGreater(len(seen),count);self.assertTrue((self.root/'cache/embeddings.jsonl').read_bytes().startswith(saved))

    def test_bad_indices_vector_dimensions_and_nonfinite_are_attempted_errors(self):
        bad=[{'data':[{'index':1,'embedding':[1,0]}]}, {'data':[{'index':0,'embedding':[0,0]}]},
             {'data':[{'index':True,'embedding':[1,0]}]}, {'data':[{'index':0,'embedding':['secret',0]}]},
             b'not-json',b'x'*(MAX_RESPONSE_BYTES+1)]
        for response in bad:
            p=self.provider();self.mock_response(p,response)
            with self.subTest(response_type=type(response).__name__),self.assertRaises(ProviderError) as caught:p.embed(['test'])
            self.assertTrue(caught.exception.request_attempted)

    def test_redirect_timeout_response_cap_and_no_local_proxy(self):
        with patch('urllib.request.build_opener',wraps=__import__('urllib.request',fromlist=['build_opener']).build_opener) as factory:p=self.provider()
        proxy,redirect=factory.call_args.args
        self.assertEqual(proxy.proxies,{});self.assertIsNone(redirect.redirect_request(None,None,302,'',{},'https://example.invalid'))
        self.mock_response(p,{'data':[{'index':0,'embedding':[1,0]}]});p.embed(['hello'])
        self.assertEqual(p.opener.open.call_args.kwargs['timeout'],180)
        request=p.opener.open.call_args.args[0];self.assertEqual(json.loads(request.data)['model'],self.config['model'])

    def test_429_shared_cooldown_without_automatic_retry(self):
        p=self.provider();p.opener=Mock();headers=Message();headers['Retry-After']='10'
        p.opener.open.side_effect=urllib.error.HTTPError(p.url,429,'fixture',headers,io.BytesIO(b'private diagnostic'))
        with self.assertRaises(ProviderUnavailable) as first:p.embed(['x'])
        self.assertEqual(first.exception.retry_after_seconds,10)
        other=self.provider();other.opener=Mock()
        with self.assertRaises(ProviderUnavailable) as second:other.embed(['x'])
        self.assertFalse(second.exception.request_attempted);other.opener.open.assert_not_called();self.assertEqual(p.opener.open.call_count,1)

    def test_remote_env_only_and_reserved_config_refused(self):
        self.config['provider']['base_url']='https://example.invalid/v1'
        with self.assertRaises(ValidationError):self.provider()
        with patch.dict(os.environ,{'DMITRY_TEST_KEY':''}),patch('nir_eval.credentials.api_key',side_effect=AssertionError('Key store forbidden')):
            with self.assertRaises(ValidationError):self.provider(allow_remote=True)
        with patch('nir_eval.credentials.api_key',side_effect=AssertionError('Key store forbidden')):self.provider(allow_remote=True)
        self.config['provider']['api_key']='never allowed'
        with self.assertRaises(ValidationError):self.provider(allow_remote=True)

    def test_budget_and_oversized_input_refuse_before_opener(self):
        self.config['max_calls']=1;p=self.provider();self.mock_response(p,{'data':[{'index':0,'embedding':[1,0]}]})
        p.embed(['x'])
        with self.assertRaises(ProviderUnavailable) as caught:p.embed(['y'])
        self.assertFalse(caught.exception.request_attempted);self.assertEqual(p.opener.open.call_count,1)
        other=self.provider();other.opener=Mock()
        with self.assertRaises(ValidationError):other.embed(['x'*200001])
        other.opener.open.assert_not_called()

    def test_provider_cost_estimate_not_reported_as_actual(self):
        p=self.provider();self.mock_response(p,{'data':[{'index':0,'embedding':[1,0]}],'usage':{'cost':.01,'opencode':{'estimated':True}}})
        p.embed(['x']);event=rows(self.root/'calls.jsonl')[-1]
        self.assertIsNone(event['cost_usd']);self.assertEqual(event['estimated_cost_usd'],.01)


if __name__=='__main__':unittest.main()
