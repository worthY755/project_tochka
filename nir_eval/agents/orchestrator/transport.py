"""Tool calling over the engine's exact bounded HTTP and shared cooldown path."""
from dataclasses import dataclass, field
import hashlib
import os
import urllib.request
import uuid

from ...api_support import validate_api_config, response_metadata
from ...native_backend import NativeProvider
from ...providers import ProviderError
from ...business.schema import ValidationError, strict_json, string

@dataclass
class ToolResponse:
    content: str=''
    tool_calls: list=field(default_factory=list)
    usage: dict=field(default_factory=dict)
    metadata: dict=field(default_factory=dict)


class ToolCallingProvider(NativeProvider):
    def __init__(self,config,allow_remote=False):
        if config.get('type')!='openai-compatible':raise ValidationError('Orchestrator requires an API provider')
        local=validate_api_config(config,allow_remote=allow_remote,require_key=False)
        env_name=config.get('api_key_env','NIR_API_KEY')
        self.config=dict(config);self.api_key=os.environ.get(env_name,'')
        if not self.api_key and not local:
            # Same Go fallback as the native transport: env var first, then the
            # locally saved OpenCode Go key for the Go endpoint. Never logged.
            from ...credentials import GO_BASE_URL,GO_KEY_ENV,saved_go_key
            if env_name==GO_KEY_ENV and config.get('base_url','').rstrip('/')==GO_BASE_URL:
                self.api_key=saved_go_key() or ''
        if not local and not self.api_key:raise ValidationError('Orchestrator API key must be supplied in its configured environment variable')
        self.session_id=str(uuid.uuid4());self.blocked_until=0
        self.url=config['base_url'].rstrip('/')+'/chat/completions'
        self.cooldown_key=(config['base_url'].rstrip('/'),hashlib.sha256(self.api_key.encode()).hexdigest())
        class NoRedirect(urllib.request.HTTPRedirectHandler):
            def redirect_request(self,req,fp,code,msg,headers,newurl):return None
        self.opener=urllib.request.build_opener(urllib.request.ProxyHandler({}) if local else urllib.request.ProxyHandler(),NoRedirect())

    def generate(self,messages,model,parameters,context,*,tools,tool_choice='required'):
        if not isinstance(parameters,dict) or {'messages','model','stream','tools','tool_choice','parallel_tool_calls'} & parameters.keys():
            raise ValidationError('Reserved API parameter overridden')
        string(model,200)
        data,seconds=self._request({'model':model,'messages':messages,'stream':False,
            **parameters,'tools':tools,'tool_choice':tool_choice,'parallel_tool_calls':False})
        def redact(value):
            if isinstance(value,str):return value.replace(self.api_key,'[REDACTED_CREDENTIAL]') if self.api_key else value
            if isinstance(value,list):return [redact(x) for x in value]
            if isinstance(value,dict):return {redact(k):redact(v) for k,v in value.items()}
            return value
        try:
            message=data['choices'][0]['message'];raw=message.get('tool_calls')
            if raw is None:raw=[]
            if not isinstance(raw,list) or len(raw)>16:raise ValueError()
            calls=[]
            for call in raw:
                function=call['function'];name=function['name'];args=function.get('arguments')
                string(call['id'],200);string(name,200)
                invalid=False
                if isinstance(args,str):
                    try:args=strict_json(args)
                    except ValidationError:args=None;invalid=True
                else:invalid=True;args=None
                calls.append({'id':redact(call['id']),'name':redact(name),'arguments':redact(args),'invalid_arguments':invalid})
            content=message.get('content') or ''
            if not isinstance(content,str):raise ValueError()
            usage=data.get('usage') if isinstance(data.get('usage'),dict) else {}
            usage={k:v for k,v in usage.items() if k in {'prompt_tokens','completion_tokens','total_tokens'} and type(v) is int and v>=0}
            meta=redact(response_metadata(data,self.config));meta.update(engine_call_seconds=seconds,request_attempted=True)
            return ToolResponse(redact(content),calls,usage,meta)
        except (KeyError,IndexError,TypeError,ValueError,AttributeError):
            error=ProviderError('Malformed orchestrator completion');error.request_attempted=True;raise error from None


class ConfiguredRouter:
    def __init__(self,config,allow_remote=False):
        from ...business.schema import fields,string,canonical,ValidationError
        fields(config,('provider','model','parameters','max_calls','max_steps'))
        string(config['model'],200);self.model=config['model'];self.parameters=config['parameters']
        if type(config['max_steps']) is not int or not 1<=config['max_steps']<=12 or type(config['max_calls']) is not int or not 1<=config['max_calls']<=100:
            raise ValidationError('Orchestrator limits: 1–12 steps, 1–100 call attempts')
        if not isinstance(self.parameters,dict) or {'model','messages','tools','tool_choice','parallel_tool_calls','stream'} & self.parameters.keys():
            raise ValidationError('Invalid orchestrator parameters')
        canonical(self.parameters)
        self.provider=ToolCallingProvider(config['provider'],allow_remote=allow_remote)
    def choose(self,messages,tools):
        return self.provider.generate(messages,self.model,self.parameters,{},tools=tools)
