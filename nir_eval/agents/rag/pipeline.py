"""Deterministic document/JIT-example preparation, separate embedding budget and evidence."""
from pathlib import Path
import math
from .chunks import estimated_tokens,chunk_document,text_sha,TOKEN_BASIS
from .ranking import bm25,rrf,cosine
from .embeddings import EmbeddingProvider,EmbeddingCache
from ._files import rows
from ...business.schema import ValidationError,fields,canonical,digest,string
from ..common import write,sha,copy_json

DEFAULTS={'threshold_tokens':4000,'chunk_tokens':1000,'overlap_fraction':.15,'top_k':5,'rrf_k':60,'embeddings':None,'cache_dir':None,'max_context_tokens':None}


def settings(value=None,*,needs_documents=False):
    value={} if value is None else value
    fields(value,(),tuple(DEFAULTS));result={**DEFAULTS,**value}
    for key in ['threshold_tokens','chunk_tokens','top_k','rrf_k']:
        if type(result[key]) is not int or not 1<=result[key]<=100000:raise ValidationError('Invalid RAG integer setting')
    fraction=result['overlap_fraction']
    if type(fraction) not in (int,float) or not math.isfinite(fraction) or not 0<=fraction<.5:raise ValidationError('Invalid RAG overlap')
    if needs_documents or result['max_context_tokens'] is not None:
        if type(result['max_context_tokens']) is not int or result['max_context_tokens']<1:raise ValidationError('Explicit positive rag.max_context_tokens required')
    if result['cache_dir'] is not None:string(result['cache_dir'],4096)
    return result


def library(path):
    loaded=rows(path)
    if not loaded:raise ValidationError('Few-shot example library must be nonempty')
    from ..runner.prompt_builder import technique_block
    for item in loaded:
        fields(item,('input','output'),('tag',))
        technique_block('few-shot',{k:item[k] for k in ['input','output']})
        if 'tag' in item:string(item['tag'],500)
    return loaded


def signature(card,plan):
    libraries={str(i):sha(s['few_shot_examples']) for i,s in enumerate(plan['solvers']) if s.get('few_shot_examples')}
    return digest({'card_sha256':digest(card),'plan':plan,'libraries':libraries})


class Preparation:
    def __init__(self,card,plan,output,*,allow_remote=False,validation_only=False,provider=None):
        self.card=card;self.plan=plan;self.output=Path(output);self.config=settings(plan.get('rag'),needs_documents=any(t.startswith('rag-') for s in plan['solvers'] for t in s['techniques']))
        self.documents=card['documents'];self.query=card['case']['task']+'\n'+card['case']['context']
        self.provider=provider
        profile=self.config['embeddings']
        if profile is not None and provider is None:
            if validation_only:raise ValidationError('Validation-only runs cannot invoke embedding APIs')
            self.provider=EmbeddingProvider(profile,allow_remote=allow_remote,journal=self.output/'embedding_calls.jsonl')
        cache=self.config['cache_dir'] or str(self.output/'cache')
        self.cache=EmbeddingCache(cache,self.provider) if self.provider else None
        self.events=[];self.chunks=[];self.retrievals=0

    def rank(self,items):
        self.retrievals+=1
        texts={item['id']:item['text'] for item in items};lexical=bm25(self.query,texts)
        if self.provider:
            ids=sorted(texts);cached=self.cache.vectors([self.query,*[texts[key] for key in ids]])
            similarities={key:cosine(cached[0]['vector'],cached[i+1]['vector']) for i,key in enumerate(ids)}
            dense=sorted(ids,key=lambda key:(-similarities[key],key))[:20]
            ranking=rrf([[key for key,_ in lexical[:20]],dense],k=self.config['rrf_k']);method='hybrid'
        else:
            similarities=dict(lexical)
            ranking=lexical+[(key,0.0) for key in sorted(texts) if key not in similarities];method='lexical_only'
            similarities.update({key:0.0 for key in texts if key not in similarities})
        self.events.append({'method':method,'lexical_ranking':lexical,'ranking':ranking,'similarities':similarities})
        return [key for key,_ in ranking],similarities,method

    def document_context(self):
        infos=[];short=[];long=[]
        for i,doc in enumerate(self.documents):
            used=estimated_tokens(doc['text'])>self.config['threshold_tokens']
            infos.append({'document_index':i,'source':doc['name'],'sha256':text_sha(doc['text']),'estimated_tokens':estimated_tokens(doc['text']),
                          'rag_used':used,'retrieval_method':None,'selected_chunk_ids':[]})
            if used:
                chunks=chunk_document(doc,i,window_tokens=self.config['chunk_tokens'],overlap_fraction=self.config['overlap_fraction'])
                long.extend(chunks)
            else:short.append(copy_json(doc))
        if not long:return copy_json(self.documents),infos,[],False
        self.chunks=long
        limit=self.config['max_context_tokens'];selected=[];docs=short[:];mapping={c['chunk_id']:c for c in long}
        if estimated_tokens(canonical(docs))>=limit:raise ValidationError('Short documents leave no RAG context budget')
        if not any(estimated_tokens(canonical([*docs,{'name':c['source'],'text':'[источник #'+c['chunk_id']+']\n'+c['text']}]))<=limit for c in long):
            raise ValidationError('RAG context budget cannot fit a chunk and its source label')
        ranked,similarities,method=self.rank([{'id':c['chunk_id'],'text':c['text']} for c in long])
        for key in ranked:
            chunk=mapping[key]
            doc={'name':chunk['source'],'text':'[источник #'+key+']\n'+chunk['text']}
            if estimated_tokens(canonical([*docs,doc]))>limit:continue
            docs.append(doc);selected.append(key)
            if len(selected)>=self.config['top_k']:break
        if not selected:raise ValidationError('RAG context budget cannot fit a chunk and its source label')
        for info in infos:
            if info['rag_used']:
                info.update(retrieval_method=method,selected_chunk_ids=[key for key in selected if mapping[key]['document_index']==info['document_index']])
        return docs,infos,selected,True

    def run(self):
        self.output.mkdir(parents=True,exist_ok=False)
        active=any(t.startswith('rag-') for s in self.plan['solvers'] for t in s['techniques'])
        docs,infos,selected,rag_used=self.document_context() if active else (copy_json(self.documents),[{'source':d['name'],'sha256':text_sha(d['text']),'estimated_tokens':estimated_tokens(d['text']),'rag_used':False,'retrieval_method':None,'selected_chunk_ids':[]} for d in self.documents],[],False)
        profiles=[]
        for i,solver in enumerate(self.plan['solvers']):
            example=copy_json(solver.get('few_shot'));source='explicit' if example is not None and 'few-shot' in solver['techniques'] else None;similarity=None;method=None;library_hash=None;tag=None
            if 'few-shot' in solver['techniques'] and solver.get('few_shot_examples'):
                path=Path(solver['few_shot_examples']);examples=library(path);library_hash=sha(path)
                write(self.output/f'library-{i:03d}.json',examples)
                items=[{'id':str(j),'text':item['input']} for j,item in enumerate(examples)]
                ranked,scores,method=self.rank(items);pick=ranked[0];item=examples[int(pick)]
                example={k:item[k] for k in ['input','output']};source='retrieved';similarity=scores[pick];tag=item.get('tag')
            if 'few-shot' in solver['techniques']:
                from ..runner.prompt_builder import build_prompt
                build_prompt(self.card,'few-shot',example)
            uses_rag=any(t.startswith('rag-') for t in solver['techniques'])
            profiles.append({'documents':docs if uses_rag else copy_json(self.documents),'rag_used':rag_used and uses_rag,'selected_chunk_ids':selected if uses_rag else [],
                'few_shot':example,'few_shot_source':source,'few_shot_similarity':similarity,'few_shot_retrieval_method':method,
                'few_shot_tag':tag,'library_sha256':library_hash})
        result={'schema_version':'agents-retrieval-v2','card_sha256':digest(self.card),'signature':signature(self.card,self.plan),
            'token_count_basis':TOKEN_BASIS,'settings':copy_json(self.config),'documents':infos,'chunks':self.chunks,'profiles':profiles,'rankings':self.events,
            'rag':{'calls':self.provider.calls if self.provider else 0,'call_scope':'embedding API attempts including failed/local cooldown refusals',
                'max_calls':self.provider.max_calls if self.provider else 0,'retrieval_method':('hybrid' if self.provider else 'lexical_only') if self.retrievals else None,
                'embedding_model':self.provider.identity if self.provider else None,'retrievals':self.retrievals,
                'context_tokens_estimate':estimated_tokens(canonical(docs)) if rag_used else None}}
        write(self.output/'prepared.json',result)
        return result
