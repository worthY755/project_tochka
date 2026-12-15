from ..common import append,now
from ...business.schema import digest
from .prompts import PROMPT_VERSION,PROMPT_SHA256

class DecisionLog:
    def __init__(self,path,model,observer=None,*,prompt_version=PROMPT_VERSION,system_prompt_sha256=PROMPT_SHA256):
        self.path=path;self.model=model;self.previous=None;self.observer=observer;self.prompt_version=prompt_version;self.system_prompt_sha256=system_prompt_sha256
    def record(self,state,call,result,*,phase='tool',latency=None,usage=None,prompt_sha256=None,metadata=None):
        value={'step':state['step'],'at_utc':now(),'model':self.model,'prompt_version':self.prompt_version,
            'system_prompt_sha256':self.system_prompt_sha256,'prompt_sha256':prompt_sha256,
            'input':{'card_sha256':state['card_ref']['card_sha256'],'runner_complete':state.get('runner_complete',False)},
            'tool_call':call,'result':result,'latency_seconds':latency,'usage':usage or {},'provider_metadata':metadata,
            'llm_calls':state.get('llm_calls',0),'phase':phase,'previous_sha256':self.previous}
        value['decision_sha256']=digest(value);append(self.path,value);self.previous=value['decision_sha256']
        if self.observer:self.observer(value)
