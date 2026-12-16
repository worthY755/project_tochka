"""Literal citation diagnostics only. Never change judge quality or selection."""
import re
from ...business.schema import load_jsonl
from ._files import append

MARKER=re.compile(r'\[источник #([^\]\n]{1,200})\]')
QUOTED=re.compile(r'(?:«([^«»]{1,10000})»|"([^"\n]{1,10000})")\s*\[источник #([^\]\n]{1,200})\]')


def check(text,chunks):
    allowed={chunk['chunk_id']:chunk['text'] for chunk in chunks}
    markers=list(MARKER.finditer(text));quoted={m.start(3):m for m in QUOTED.finditer(text)}
    errors=[];valid=0
    if not markers:errors.append('missing_citations')
    for marker in markers:
        source=marker.group(1);match=quoted.get(marker.start(1))
        if source not in allowed:errors.append('unknown_or_unseen_source')
        elif match is None:errors.append('citation_without_literal_quote')
        elif not (match.group(1) or match.group(2)).strip() or (match.group(1) or match.group(2)) not in allowed[source]:errors.append('quote_not_in_source')
        else:valid+=1
    return {'status':'passed' if not errors else 'failed','citations':len(markers),'valid_citations':valid,
            'errors':errors,'affects_quality':False}


def write_diagnostics(root,prepared):
    path=root/'retrieval'/'citations.jsonl';counts={'passed':0,'failed':0,'not_evaluated':0}
    for i,profile in enumerate(prepared['profiles']):
        if not profile['rag_used']:continue
        selected=[c for c in prepared['chunks'] if c['chunk_id'] in profile['selected_chunk_ids']]
        for response in load_jsonl(root/f'solver-{i:03d}'/'responses.jsonl'):
            if not response['configuration'].removeprefix('solver-base-v1-').startswith('rag-'):continue
            diagnostic=check(response['response'],selected) if response['status']=='ok' else {'status':'not_evaluated','errors':None,'affects_quality':False}
            append(path,{k:response[k] for k in ['id','model','configuration','repetition']}|diagnostic)
            counts[diagnostic['status']]+=1
    return counts if path.exists() else None
