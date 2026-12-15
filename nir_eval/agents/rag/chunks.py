"""Character-exact chunk spans with an explicitly approximate UTF-8 token proxy."""
from bisect import bisect_left,bisect_right
import hashlib
import math
import re
from ...business.schema import ValidationError

TOKEN_BASIS='estimate:ceil(utf8_bytes/4); not a model tokenizer'


def estimated_tokens(text):return math.ceil(len(text.encode('utf-8'))/4)
def text_sha(text):return hashlib.sha256(text.encode('utf-8')).hexdigest()


def chunk_document(document,index,*,window_tokens=1000,overlap_fraction=.15):
    text=document['text'];prefix=[0]
    for char in text:prefix.append(prefix[-1]+len(char.encode('utf-8')))
    boundaries=sorted({m.end() for m in re.finditer(r'\n[ \t]*\n',text)}|{len(text)})
    headings=[(m.start(),m.group(1).strip()) for m in re.finditer(r'^#{1,6}[ \t]+(.+)$',text,re.M)]
    boundaries=sorted(set(boundaries)|{position for position,_ in headings if position>0})
    result=[];start=0
    while start<len(text):
        maximum=min(len(text),max(start+1,bisect_right(prefix,prefix[start]+window_tokens*4)-1))
        minimum=bisect_left(prefix,prefix[start]+window_tokens*2)
        candidates=[x for x in boundaries[bisect_right(boundaries,start):bisect_right(boundaries,maximum)] if x>=minimum]
        end=candidates[-1] if candidates else maximum
        part=text[start:end];fingerprint=text_sha(part)
        section=next((heading for position,heading in reversed(headings) if position<=start),None)
        result.append({'source':document['name'],'document_index':index,'section':section,'chunk_id':f'd{index}-{start}-{end}-{fingerprint[:10]}',
            'sha256':fingerprint,'span':{'start':start,'end':end,'unit':'unicode_code_points'},'text':part,'estimated_tokens':estimated_tokens(part)})
        if end==len(text):break
        overlap=math.ceil(window_tokens*4*overlap_fraction)
        start=max(start+1,bisect_left(prefix,max(prefix[start+1],prefix[end]-overlap))) if overlap else end
    return result
