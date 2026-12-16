"""Deterministic BM25, cosine and RRF; no learned or hidden relevance defaults."""
from collections import Counter
import math
import re
import unicodedata
from ..business.schema import ValidationError,canonical


def tokens(text):
    return re.findall(r'[^\W_]+',unicodedata.normalize('NFKC',text).casefold(),re.UNICODE)


def key_text(key):
    # Values only: JSON field labels must not create artificial lexical overlap.
    parts=[key['task'],key['context']]
    parts.extend(d['name']+'\n'+d['text'] for d in key['documents'])
    parts.extend(c['id']+' '+c['description']+' '+str(c['weight']) for c in key['criteria'])
    parts.extend(c['id']+' '+c['description'] for c in key['critical_errors'])
    return '\n'.join(parts)


def bm25(query,documents,*,k1=1.2,b=.75):
    if not math.isfinite(k1) or k1<=0 or not math.isfinite(b) or not 0<=b<=1:raise ValidationError('Invalid BM25 parameters')
    if not documents:return []
    terms=sorted(set(tokens(query)));counts={key:Counter(tokens(text)) for key,text in documents.items()}
    lengths={key:sum(c.values()) for key,c in counts.items()};average=sum(lengths.values())/len(counts)
    if not average or not terms:return []
    query_terms=set(terms)
    df=Counter(term for c in counts.values() for term in c if term in query_terms)
    scores={}
    for key,c in counts.items():
        score=0.0
        for term in sorted(query_terms.intersection(c)):
            frequency=c[term]
            if frequency:
                idf=math.log1p((len(counts)-df[term]+.5)/(df[term]+.5))
                score+=idf*frequency*(k1+1)/(frequency+k1*(1-b+b*lengths[key]/average))
        if score>0:scores[key]=score
    return sorted(scores.items(),key=lambda item:(-item[1],item[0]))


def unit_vector(vector):
    if not isinstance(vector,list) or not 1<=len(vector)<=32768 or any(type(x) not in (int,float) or not math.isfinite(x) for x in vector):
        raise ValidationError('Invalid finite embedding vector')
    scale=max(abs(x) for x in vector)
    if not scale:raise ValidationError('Zero embedding vector')
    scaled=[x/scale for x in vector];norm=math.sqrt(sum(x*x for x in scaled))
    return [x/norm for x in scaled]


def cosine(left,right):
    if len(left)!=len(right):raise ValidationError('Embedding dimensions differ')
    return max(-1.0,min(1.0,math.fsum(a*b for a,b in zip(unit_vector(left),unit_vector(right)))))


def rrf(rankings,*,k=60):
    if type(k) is not int or k<1:raise ValidationError('Invalid RRF k')
    scores={}
    for ranking in rankings:
        seen=set()
        for rank,item in enumerate(ranking,1):
            if item in seen:raise ValidationError('Duplicate document in ranking')
            seen.add(item);scores[item]=scores.get(item,0)+1/(k+rank)
    return sorted(scores.items(),key=lambda item:(-item[1],item[0]))
