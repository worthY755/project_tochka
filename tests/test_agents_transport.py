"""Bounded tool transport using mocked openers; no sockets or real models."""
import io
import json
from email.message import Message
import os
import unittest
from unittest.mock import Mock,patch
import urllib.error
import urllib.request

from nir_eval.agents.orchestrator.transport import ToolCallingProvider
from nir_eval.agents.orchestrator.tools import definitions
from nir_eval.native_backend import NativeProvider,MAX_RESPONSE_BYTES
from nir_eval.business.schema import ValidationError
from nir_eval.providers import ProviderError,ProviderUnavailable


class TransportTests(unittest.TestCase):
    def setUp(self):
        self.config={'type':'openai-compatible','base_url':'http://127.0.0.1:9/tool-transport-test/v1','api_key_env':'AGENTS_TEST_KEY'}
        self.env=patch.dict(os.environ,{'AGENTS_TEST_KEY':'FIXTURE-SECRET-KEY'});self.env.start();self.addCleanup(self.env.stop)
        from nir_eval.native_backend import _COOLDOWNS
        _COOLDOWNS.clear();self.addCleanup(_COOLDOWNS.clear)

    def provider(self):return ToolCallingProvider(self.config)
    def completion(self,**changes):
        message={'content':None,'tool_calls':[{'id':'one','type':'function','function':{'name':'finish','arguments':'{"summary":"fixture"}'}}]}
        message.update(changes)
        return {'choices':[{'message':message,'finish_reason':'tool_calls'}],'model':'fixture-model','usage':{'prompt_tokens':10,'completion_tokens':2,'total_tokens':12}}
    def respond(self,provider,value):
        raw=value if isinstance(value,bytes) else json.dumps(value).encode()
        response=io.BytesIO(raw);provider.opener=Mock();provider.opener.open.return_value=response
        return response
    def generate(self,p,parameters=None):return p.generate([{'role':'system','content':'fixture'}],'fixture-model',parameters or {},{},tools=definitions())

    def test_normalizes_null_text_and_tool_args_usage_and_env_auth(self):
        p=self.provider();self.respond(p,self.completion());result=self.generate(p)
        self.assertEqual(result.content,'');self.assertEqual(result.tool_calls[0]['arguments'],{'summary':'fixture'})
        self.assertEqual(result.usage['total_tokens'],12);self.assertIsNone(result.metadata['cost_usd'])
        self.assertTrue(result.metadata['request_attempted'])
        request=p.opener.open.call_args.args[0];body=json.loads(request.data)
        self.assertEqual(request.get_header('Authorization'),'Bearer FIXTURE-SECRET-KEY')
        self.assertFalse(body['stream']);self.assertFalse(body['parallel_tool_calls'])
        self.assertEqual(body['tools'],definitions());self.assertEqual(body['tool_choice'],'required')
        self.assertEqual(p.opener.open.call_args.kwargs['timeout'],180)

    def test_redacts_credentials_in_text_args_ids_and_metadata(self):
        p=self.provider();raw=self.completion(content='FIXTURE-SECRET-KEY')
        raw['model']='FIXTURE-SECRET-KEY';raw['choices'][0]['message']['tool_calls'][0]['function']['arguments']='{"summary":"FIXTURE-SECRET-KEY"}'
        self.respond(p,raw);result=self.generate(p)
        self.assertNotIn('FIXTURE-SECRET-KEY',repr(result));self.assertIn('[REDACTED_CREDENTIAL]',result.content)

    def test_malformed_argument_json_is_a_controlled_invalid_call(self):
        for args in ['not-json','{"summary":NaN}',{},'[]']:
            p=self.provider();raw=self.completion();raw['choices'][0]['message']['tool_calls'][0]['function']['arguments']=args
            self.respond(p,raw);result=self.generate(p)
            if args!='[]':self.assertTrue(result.tool_calls[0]['invalid_arguments'])
            else:self.assertEqual(result.tool_calls[0]['arguments'],[])

    def test_invalid_envelope_and_oversize_response_are_attempted_errors(self):
        for raw in [b'not-json',b'{}',b'[]',b'\xff',b'{"choices":[{"message":null}]}',b'x'*(MAX_RESPONSE_BYTES+1)]:
            p=self.provider();self.respond(p,raw)
            with self.subTest(raw_len=len(raw)),self.assertRaises(ProviderError) as caught:self.generate(p)
            self.assertTrue(caught.exception.request_attempted)

    def test_shared_retry_after_cooldown_blocks_new_provider_without_retry(self):
        p=self.provider();p.opener=Mock();headers=Message();headers['Retry-After']='30'
        p.opener.open.side_effect=urllib.error.HTTPError(p.url,429,'fixture',headers,io.BytesIO(b'private diagnostic'))
        with self.assertRaises(ProviderUnavailable) as caught:self.generate(p)
        self.assertEqual(caught.exception.retry_after_seconds,30);self.assertTrue(caught.exception.request_attempted)
        other=self.provider();other.opener=Mock()
        with self.assertRaises(ProviderUnavailable) as second:self.generate(other)
        self.assertFalse(second.exception.request_attempted);other.opener.open.assert_not_called();self.assertEqual(p.opener.open.call_count,1)
        native=NativeProvider(self.config);native.opener=Mock()
        with self.assertRaises(ProviderUnavailable):native.generate([], 'fixture',{}, {})
        native.opener.open.assert_not_called()

    def test_redirect_handler_and_localhost_proxy_policy(self):
        with patch('urllib.request.build_opener',wraps=urllib.request.build_opener) as factory:p=self.provider()
        proxy,redirect=factory.call_args.args
        self.assertEqual(proxy.proxies,{})
        self.assertIsNone(redirect.redirect_request(None,None,302,'fixture',{},'https://example.invalid'))
        p.opener=Mock();p.opener.open.side_effect=urllib.error.HTTPError(p.url,302,'redirect',{},io.BytesIO(b''))
        with self.assertRaises(ProviderError):self.generate(p)
        self.assertEqual(p.opener.open.call_count,1)

    def test_remote_requires_flag_and_environment_only_credentials(self):
        remote={**self.config,'base_url':'https://example.invalid/v1'}
        with self.assertRaises(ValidationError):ToolCallingProvider(remote)
        with patch.dict(os.environ,{'AGENTS_TEST_KEY':''}),patch('nir_eval.credentials.api_key',side_effect=AssertionError('Key store forbidden')):
            with self.assertRaises(ValidationError):ToolCallingProvider(remote,allow_remote=True)
        with patch('nir_eval.credentials.api_key',side_effect=AssertionError('Key store forbidden')):
            ToolCallingProvider(remote,allow_remote=True)
        for value in [{**self.config,'api_key':'secret'},{**self.config,'base_url':'http://user:pass@127.0.0.1/v1'}]:
            with self.assertRaises(ValidationError):ToolCallingProvider(value)

    def test_reserved_parameters_never_reach_network(self):
        for name in ['stream','model','messages','tools','tool_choice','parallel_tool_calls']:
            p=self.provider();p.opener=Mock()
            with self.subTest(name=name),self.assertRaises(ValidationError):self.generate(p,{name:True})
            p.opener.open.assert_not_called()

    def test_free_text_remains_no_tool_calls_and_invalid_usage_is_unknown(self):
        p=self.provider();raw=self.completion(content='Just finish',tool_calls=None)
        raw['usage']={'prompt_tokens':True,'completion_tokens':-1,'total_tokens':'12'}
        self.respond(p,raw);result=self.generate(p)
        self.assertEqual(result.tool_calls,[]);self.assertEqual(result.usage,{})


if __name__=='__main__':unittest.main()
