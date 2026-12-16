"""Environment-only /embeddings over the existing bounded native HTTP path."""
from datetime import datetime,timezone
import hashlib
import math
import os
from pathlib import Path
import time
import urllib.request
import uuid

from ...api_support import validate_api_config
from ...native_backend import NativeProvider
from ...business.schema import ValidationError,fields,string,digest,canonical
from ...providers import ProviderError,ProviderUnavailable
from .ranking import unit_vector
from ._files import append,rows,locked


def text_sha(text):return hashlib.sha256(text.encode('utf-8')).hexdigest()


def now():return datetime.now(timezone.utc).isoformat()


class EmbeddingProvider(NativeProvider):
    def __init__(self,config,*,allow_remote=False,journal=None):
        fields(config,('provider','model','model_version','max_calls'))
        string(config['model'],200);string(config['model_version'],200)
        if type(config['max_calls']) is not int or not 1<=config['max_calls']<=10000:raise ValidationError('Explicit embedding max_calls required')
        provider=config['provider']
        if not isinstance(provider,dict) or provider.get('type')!='openai-compatible':raise ValidationError('API embeddings required')
        local=validate_api_config(provider,allow_remote=allow_remote,require_key=False)
        self.config=dict(provider);self.model=config['model'];self.model_version=config['model_version']
        self.max_calls=config['max_calls'];self.calls=0;self.journal=Path(journal) if journal else None
        env_name=provider.get('api_key_env','NIR_API_KEY')
        self.api_key=os.environ.get(env_name,'')
        if not self.api_key and not local:
            # Same Go fallback as the native transport: env var first, then the
            # locally saved OpenCode Go key for the Go endpoint. Never logged.
            from ...credentials import GO_BASE_URL,GO_KEY_ENV,saved_go_key
            if env_name==GO_KEY_ENV and provider.get('base_url','').rstrip('/')==GO_BASE_URL:
                self.api_key=saved_go_key() or ''
        if not local and not self.api_key:raise ValidationError('Embedding key must be supplied through api_key_env')
        self.session_id=str(uuid.uuid4());self.blocked_until=0
        self.url=provider['base_url'].rstrip('/')+'/embeddings'
        self.cooldown_key=(provider['base_url'].rstrip('/'),hashlib.sha256(self.api_key.encode()).hexdigest())
        class NoRedirect(urllib.request.HTTPRedirectHandler):
            def redirect_request(self,*args,**kwargs):return None
        self.opener=urllib.request.build_opener(urllib.request.ProxyHandler({}) if local else urllib.request.ProxyHandler(),NoRedirect())
        self.identity={'model':self.model,'model_version':self.model_version,'endpoint_sha256':digest(provider['base_url'].rstrip('/'))}

    def event(self,value):
        if self.journal:
            with locked(self.journal.parent,'embedding-calls'):append(self.journal,value)

    def embed(self,texts):
        if not isinstance(texts,list) or not 1<=len(texts)<=32 or any(not isinstance(t,str) or not t.strip() for t in texts):
            raise ValidationError('Embeddings need 1–32 nonempty texts')
        if len(canonical(texts).encode('utf-8'))>200000:raise ValidationError('Embedding input exceeds 200KB; no silent truncation')
        if self.calls>=self.max_calls:
            error=ProviderUnavailable('embedding_call_budget_exhausted');error.request_attempted=False;raise error
        self.calls+=1
        event={'call':self.calls,'session_id':self.session_id,'at_utc':now(),'identity':self.identity,'input_sha256':[text_sha(t) for t in texts],
               'status':'pending','usage':{},'cost_usd':None,'request_attempted':None}
        self.event(event);started=time.monotonic()
        try:
            data,seconds=self._request({'model':self.model,'input':texts,'encoding_format':'float'})
            try:
                raw=data['data']
                if not isinstance(raw,list) or len(raw)!=len(texts):raise ValueError()
                indexed={}
                for item in raw:
                    index=item['index']
                    if type(index) is not int or not 0<=index<len(texts) or index in indexed:raise ValueError()
                    vector=item['embedding'];unit_vector(vector);indexed[index]=vector
                if len({len(v) for v in indexed.values()})!=1:raise ValueError()
                usage=data.get('usage') if isinstance(data.get('usage'),dict) else {}
                event['usage']={k:v for k,v in usage.items() if k in {'prompt_tokens','total_tokens'} and type(v) is int and v>=0}
                value=usage.get('cost')
                if type(value) in (float,int) and math.isfinite(value) and value>=0:
                    details=usage.get('opencode') if isinstance(usage.get('opencode'),dict) else {}
                    if details.get('estimated') is True:event.update(estimated_cost_usd=value,cost_basis='provider_estimate')
                    else:event.update(cost_usd=value,cost_basis='provider_reported')
                reported=data.get('model')
                reported=reported.replace(self.api_key,'[REDACTED_CREDENTIAL]') if isinstance(reported,str) and self.api_key else reported
                if reported is not None and not isinstance(reported,str):raise ValueError()
                result={'vectors':[indexed[i] for i in range(len(texts))],'reported_model':reported,'identity':self.identity}
            except (KeyError,ValueError,TypeError,AttributeError):
                error=ProviderError('Malformed embedding response');error.request_attempted=True;raise error from None
            event.update(status='ok',request_attempted=True,reported_model=reported)
            return result
        except ProviderError as exc:
            event.update(status='provider_error',request_attempted=getattr(exc,'request_attempted',None))
            if hasattr(exc,'retry_after_seconds'):event['retry_after_seconds']=exc.retry_after_seconds
            raise
        finally:
            event['latency_seconds']=round(time.monotonic()-started,6);self.event(event)


class EmbeddingCache:
    def __init__(self,root,provider):self.root=Path(root);self.provider=provider
    def vectors(self,texts):
        # Lock includes the request: concurrent callers cannot charge twice for the same text.
        with locked(self.root,'embeddings'):
            path=self.root/'embeddings.jsonl';saved={}
            for row in rows(path):
                fields(row,('schema_version','identity','text_sha256','vector','reported_model','recorded_at_utc','row_sha256'))
                original=dict(row);fingerprint=original.pop('row_sha256')
                if row['schema_version']!='rag-embedding-v1' or digest(original)!=fingerprint:raise ValidationError('Embedding cache fingerprint mismatch')
                if not isinstance(row['text_sha256'],str) or len(row['text_sha256'])!=64 or any(c not in '0123456789abcdef' for c in row['text_sha256']):
                    raise ValidationError('Invalid cached text hash')
                fields(row['identity'],('model','model_version','endpoint_sha256'))
                string(row['identity']['model'],200);string(row['identity']['model_version'],200)
                unit_vector(row['vector'])
                key=(digest(row['identity']),row['text_sha256'])
                if key in saved:raise ValidationError('Duplicate embedding cache key')
                saved[key]=row
            identity=self.provider.identity;prefix=digest(identity)
            unique={text_sha(text):text for text in texts};missing=[h for h in unique if (prefix,h) not in saved]
            if len(saved)+len(missing)>10000:raise ValidationError('Embedding cache exceeds 10000 rows')
            if any(len(canonical([text]).encode('utf-8'))>200000 for text in unique.values()):
                raise ValidationError('Embedding text exceeds 200KB; no silent truncation')
            dimensions={len(row['vector']) for (model_hash,_),row in saved.items() if model_hash==prefix}
            if len(dimensions)>1:raise ValidationError('Cached embedding dimensions differ; use a new model_version')
            while missing:
                # Probe one vector if dimensions are unknown. Later batches stay
                # below both input and bounded-response envelopes for float JSON.
                limit=min(32,max(1,700000//(next(iter(dimensions))*32))) if dimensions else 1
                batch=[]
                for fingerprint in missing[:limit]:
                    proposal=batch+[fingerprint]
                    if len(canonical([unique[h] for h in proposal]).encode('utf-8'))>200000:break
                    batch=proposal
                result=self.provider.embed([unique[h] for h in batch])
                if not isinstance(result,dict) or not isinstance(result.get('vectors'),list) or len(result['vectors'])!=len(batch):
                    raise ValidationError('Embedding provider returned an incomplete batch')
                for vector in result['vectors']:unit_vector(vector)
                new_dimensions={len(vector) for vector in result['vectors']}
                if len(new_dimensions)!=1 or dimensions and new_dimensions!=dimensions:
                    raise ValidationError('Embedding dimensions changed; use a new model_version')
                dimensions=new_dimensions
                for fingerprint,vector in zip(batch,result['vectors']):
                    row={'schema_version':'rag-embedding-v1','identity':identity,'text_sha256':fingerprint,'vector':vector,
                         'reported_model':result['reported_model'],'recorded_at_utc':now()}
                    row['row_sha256']=digest(row);append(path,row);saved[(prefix,fingerprint)]=row
                missing=missing[len(batch):]
            selected=[saved[(prefix,text_sha(t))] for t in texts]
            if len({len(row['vector']) for row in selected})>1:raise ValidationError('Cached embedding dimensions differ; use a new model_version')
            return selected
