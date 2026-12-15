"""Verified append-only knowledge and deterministic hybrid retrieval for the selector."""
from datetime import datetime,timezone
import math
from pathlib import Path

from .agent import ModelSelector
from .evidence import verified_comparison,read,policy
from .retrieval import key_text,bm25,cosine,rrf
from .embeddings import EmbeddingCache
from ._files import append,rows,locked
from ..agents.knowledge import validate_entry,fingerprint
from ..agents.runner.card_adapter import load_export,ConfirmedExport
from ..business.schema import ValidationError,fields,string,digest,canonical,identifier,number,load_jsonl,strict_json
from ..process_analyst.schema import validate_card,solver_case,validate_documents
from ..providers import ProviderError


def now():return datetime.now(timezone.utc)


def key_for(card):
    return {'task':card['case']['task'],'context':card['case']['context'],'documents':card['documents'],
            'criteria':card['rubric']['criteria'],'critical_errors':card['rubric']['critical_errors'],'role':'solver'}


def validate_key(key):
    fields(key,('task','context','documents','criteria','critical_errors','role'))
    string(key['task']);string(key['context'],nonempty=False);string(key['role'],120)
    validate_documents(key['documents'])
    if not isinstance(key['criteria'],list) or not key['criteria'] or not isinstance(key['critical_errors'],list):raise ValidationError('Invalid similarity rubric')
    for group in ['criteria','critical_errors']:
        seen=set()
        for item in key[group]:
            fields(item,('id','description','weight') if group=='criteria' else ('id','description'))
            identifier(item['id']);string(item['description'])
            if item['id'] in seen:raise ValidationError('Duplicate rubric key')
            seen.add(item['id'])
            if group=='criteria':number(item['weight'],.001,1000)
    return key


def reference(export):
    return strict_json(canonical({**export.card_ref(),'similarity_key':key_for(export.card),'policy':export.policy}))


def experiment_root(path):
    if not isinstance(path,(str,Path)) or not str(path).strip():raise ValidationError('Explicit experiment path required')
    root=Path(path).resolve()
    return root/'matrix' if (root/'matrix/experiment-manifest.json').is_file() else root


def comparison(source,p,allow_synthetic):
    source=experiment_root(source)
    try:result,_=verified_comparison(source,p,allow_synthetic=allow_synthetic)
    except (ValueError,TypeError,KeyError,IndexError,AttributeError,RecursionError):
        raise ValidationError('Invalid or unverified source experiment') from None
    manifest=read(source/'experiment-manifest.json')
    if manifest.get('validation_only'):raise ValidationError('Validation-only runs cannot become model knowledge')
    return source,result


def facts(result):
    winner=result.get('selected')
    return ({k:winner[k] for k in ['model','configuration']} if winner else None,
            winner['judge_coverage'] if winner else None)


def selection_hashes(result):
    # Existing selector and orchestrator use the same code selection with two
    # explicitly documented metadata wrappers. All accepted hashes derive from it.
    base=dict(result);base.pop('evidence_kind',None);base.pop('source_experiment_sha256',None)
    return {digest(result),digest(base),digest({**base,'validation_only':False})}


def check_card_source(card,source):
    cases=load_jsonl(source/'inputs/cases.jsonl');rubrics=load_jsonl(source/'inputs/rubrics.jsonl')
    if solver_case(card) not in cases or card['rubric'] not in rubrics:raise ValidationError('Card task/rubric is not measured by this source')
    return [case['id'] for case in cases]


def make_entry(card_export,experiment,*,allow_synthetic=False):
    export=card_export if isinstance(card_export,ConfirmedExport) else load_export(card_export)
    source,result=comparison(experiment,export.policy,allow_synthetic)
    case_ids=check_card_source(export.card,source);winner,coverage=facts(result)
    entry = {'schema_version':'knowledge-entry-v1','card_sha256':digest(export.card),'process_name':export.card['process']['name'],
        'case_ids':case_ids,'similarity_key':key_for(export.card),'policy':export.policy,'winner':winner,
        'per_config_stats':result['candidates'],'coverage':coverage,
        'provenance':{'experiment':str(source),'source_experiment_sha256':result['source_experiment_sha256'],
                      'selection_sha256':digest(result),'sources':result['sources'],
                      'card_snapshot':export.card,'confirmation':export.confirmation,'validation_only':False,
                      'evidence_kind':result['evidence_kind']},'recorded_at_utc':now().isoformat()}
    return strict_json(canonical(entry))


class KnowledgeBase:
    """Implements the unchanged search/record protocol; no changes to graph edges."""
    def __init__(self,directory,*,threshold,embedding_provider=None,max_age_seconds=None,
                 record_experiment=None,card_export=None,allow_synthetic=False,top_k=20,rrf_k=60,clock=now):
        if type(threshold) not in (int,float) or not math.isfinite(threshold) or threshold<0 or (embedding_provider and threshold>1):
            raise ValidationError('Explicit threshold required: BM25 >=0, hybrid cosine 0..1')
        if max_age_seconds is not None and (type(max_age_seconds) not in (int,float) or not math.isfinite(max_age_seconds) or max_age_seconds<0):
            raise ValidationError('max_age_seconds must be nonnegative or null')
        if type(top_k) is not int or not 1<=top_k<=100 or type(rrf_k) is not int or not 1<=rrf_k<=10000:raise ValidationError('Invalid retrieval limits')
        self.root=Path(directory).resolve()
        if any((parent/'experiment-manifest.json').is_file() for parent in [self.root,*self.root.parents]):
            raise ValidationError('Knowledge directory must be outside source experiments')
        self.threshold=threshold;self.provider=embedding_provider
        self.max_age_seconds=max_age_seconds;self.record_experiment=record_experiment;self.card_export=card_export
        self.allow_synthetic=allow_synthetic;self.top_k=top_k;self.rrf_k=rrf_k;self.clock=clock;self.last_hit=None

    def _export(self,entry,source):
        prov=entry['provenance']
        if 'card_snapshot' in prov:
            card=validate_card(prov['card_snapshot']);confirmation=prov.get('confirmation')
            if not isinstance(confirmation,dict) or confirmation.get('card_sha256')!=digest(card):raise ValidationError('Knowledge card confirmation mismatch')
            try:
                if datetime.fromisoformat(confirmation['confirmed_at_utc']).tzinfo is None:raise ValueError()
            except (KeyError,ValueError,TypeError):raise ValidationError('Invalid knowledge confirmation timestamp') from None
            return card,confirmation
        candidates=[self.card_export,source.parent/'analyst-export',source/'analyst-export']
        for path in candidates:
            if path and Path(path).is_dir():
                export=load_export(path)
                if digest(export.card)==entry['card_sha256']:return export.card,export.confirmation
        raise ValidationError('Confirmed card snapshot/export required for knowledge recording')

    def _verify(self,entry,source):
        validate_entry(entry);policy(entry['policy']);validate_key(entry['similarity_key'])
        if entry['provenance'].get('validation_only'):raise ValidationError('Demo knowledge is not model evidence')
        source,result=comparison(source,entry['policy'],self.allow_synthetic)
        card,confirmation=self._export(entry,source)
        if digest(card)!=entry['card_sha256'] or card['process']['name']!=entry['process_name'] or key_for(card)!=entry['similarity_key'] or card['policy']!=entry['policy']:
            raise ValidationError('Knowledge key/policy differs from confirmed card')
        if entry['case_ids']!=check_card_source(card,source):raise ValidationError('Knowledge case IDs differ from measured source')
        winner,coverage=facts(result)
        if (entry['provenance']['selection_sha256'] not in selection_hashes(result) or entry['per_config_stats']!=result['candidates']
                or entry['winner']!=winner or entry['coverage']!=coverage or entry['provenance'].get('sources')!=result['sources']):
            raise ValidationError('Knowledge requires the actual completed SelectionResult')
        expected=entry['provenance'].get('source_experiment_sha256')
        if expected is not None and expected!=result['source_experiment_sha256']:raise ValidationError('Knowledge source fingerprint changed')
        return source,result,card,confirmation

    def record(self,entry):
        # Work on a copy: the caller's entry and source artifacts stay unchanged.
        from ..business.schema import strict_json
        value=strict_json(canonical(entry));validate_entry(value)
        candidates=[value['provenance'].get('experiment'),self.record_experiment,self.last_hit]
        verified=None
        for candidate in candidates:
            if candidate:
                try:verified=self._verify(value,candidate);break
                except (ValidationError,OSError):continue
        if verified is None:raise ValidationError('No verified experiment/SelectionResult bound to this entry')
        source,result,card,confirmation=verified
        value['provenance'].update(experiment=str(source),source_experiment_sha256=result['source_experiment_sha256'],
            card_snapshot=card,confirmation=confirmation,evidence_kind=result['evidence_kind'],
            embedding_model=self.provider.identity if self.provider else None)
        identity=digest({k:value[k] for k in ['card_sha256','policy']} | {'source':result['source_experiment_sha256'],'sources':value['provenance']['sources']})
        with locked(self.root,'knowledge') as file_locking:
            old=rows(self.root/'knowledge_entries.jsonl')
            for previous in old:
                validate_entry(previous)
                old_id=digest({k:previous[k] for k in ['card_sha256','policy']} | {'source':previous['provenance'].get('source_experiment_sha256'),'sources':previous['provenance'].get('sources')})
                if old_id==identity:
                    self._verify(previous,previous['provenance']['experiment'])
                    return
            if len(old)>=10000:raise ValidationError('Knowledge file exceeds 10000 rows')
            value['provenance']['storage_locking']='fcntl.flock' if file_locking else 'thread-only-no-process-lock'
            append(self.root/'knowledge_entries.jsonl',value)

    def _audit(self,ref,result,**extra):
        with locked(self.root,'retrieval'):
            append(self.root/'retrieval.jsonl',{'schema_version':'knowledge-search-v1','at_utc':self.clock().isoformat(),
                'query_card_sha256':ref.get('card_sha256'),'threshold':self.threshold,'calibrated':False,'result':result,**extra})
        return result

    def search(self,card_ref):
        fields(card_ref,('schema_version','card_sha256','process','case_ids'),('similarity_key','policy'))
        if card_ref['schema_version']!='process-analyst-v1':raise ValidationError('Unknown search card schema')
        fingerprint(card_ref['card_sha256']);fields(card_ref['process'],('name','goal'));string(card_ref['process']['name'],500)
        string(card_ref['process']['goal'],10000)
        if not isinstance(card_ref['case_ids'],list) or not 1<=len(card_ref['case_ids'])<=10000:raise ValidationError('Explicit case IDs required')
        for case_id in card_ref['case_ids']:identifier(case_id)
        if 'policy' in card_ref:policy(card_ref['policy'])
        if 'similarity_key' not in card_ref:return self._audit(card_ref,{'reason':'missing_similarity_key'})
        query_key=validate_key(card_ref['similarity_key']);query=key_text(query_key)
        stored=rows(self.root/'knowledge_entries.jsonl');entries={};rejected=0;freshness={}
        for entry in stored:
            validate_entry(entry)
            if entry['process_name']!=card_ref['process']['name'] or entry['similarity_key'].get('role')!=query_key['role']:continue
            stamp=datetime.fromisoformat(entry['recorded_at_utc']);age=(self.clock()-stamp).total_seconds()
            if age<0 or self.max_age_seconds is not None and age>self.max_age_seconds:rejected+=1;continue
            try:self._verify(entry,entry['provenance'].get('experiment'))
            except (ValidationError,OSError,TypeError):rejected+=1;continue
            key=digest(entry);entries[key]=entry
            freshness[key]={'recorded_at_utc':entry['recorded_at_utc'],'age_seconds':age,'max_age_seconds':self.max_age_seconds}
        if not entries:return self._audit(card_ref,{'reason':'empty_base' if not stored else 'no_verified_fresh_entries'},rejected_entries=rejected)
        documents={key:key_text(entry['similarity_key']) for key,entry in entries.items()}
        lexical=bm25(query,documents)[:self.top_k];method='lexical_only';score_type='bm25';similarities=dict(lexical)
        ranking=lexical;embedding_meta=None
        if self.provider:
            try:
                keys=sorted(documents);cached=EmbeddingCache(self.root,self.provider).vectors([query,*[documents[k] for k in keys]])
                similarities={key:cosine(cached[0]['vector'],cached[i+1]['vector']) for i,key in enumerate(keys)}
                dense=sorted(similarities,key=lambda key:(-similarities[key],key))[:self.top_k]
                ranking=rrf([[k for k,_ in lexical],dense],k=self.rrf_k)
                method='hybrid';score_type='cosine';embedding_meta={**self.provider.identity,'reported_model':cached[0]['reported_model']}
            except ProviderError:
                # Threshold units cannot silently switch from cosine to BM25.
                return self._audit(card_ref,{'reason':'embeddings_unavailable'},retrieval_method='hybrid_unavailable',lexical_ranking=lexical)
        active=set()
        checked=self.clock()
        for key in entries:
            age=(checked-datetime.fromisoformat(entries[key]['recorded_at_utc'])).total_seconds()
            freshness[key].update(age_seconds=age,checked_at_utc=checked.isoformat())
            if age>=0 and (self.max_age_seconds is None or age<=self.max_age_seconds):active.add(key)
        eligible=[(key,score) for key,score in ranking if key in active and similarities.get(key,0)>=self.threshold and (self.provider or similarities.get(key,0)>0)]
        if not eligible:return self._audit(card_ref,{'reason':'below_threshold' if active else 'no_verified_fresh_entries'},retrieval_method=method,score_type=score_type,lexical_ranking=lexical,ranking=ranking)
        key,rank_score=eligible[0];entry=entries[key];self.last_hit=entry['provenance']['experiment']
        details=[{k:c[k] for k in ['model','configuration','judge_coverage','judge_unknown']} for c in entry['per_config_stats']]
        hit={'experiment':self.last_hit,'entry_sha256':key,'card_sha256_записи':entry['card_sha256'],
             'similarity':similarities[key],'score_type':score_type,'retrieval_method':method,'coverage':entry['coverage'],
             'coverage_details':details,'incomplete_coverage':any(x['judge_coverage']<1 for x in details),
             'freshness':freshness[key],'threshold':self.threshold,'calibrated':False,
             'embedding_model':embedding_meta,'recorded_embedding_model':entry['provenance'].get('embedding_model'),
             'evidence_kind':entry['provenance']['evidence_kind'],'rrf_score':rank_score if method=='hybrid' else None}
        return self._audit(card_ref,hit,lexical_ranking=lexical,ranking=ranking,rejected_entries=rejected)

    def search_and_recommend(self,card_export,*,selector=None):
        export=card_export if isinstance(card_export,ConfirmedExport) else load_export(card_export)
        hit=self.search(reference(export))
        if 'reason' in hit:return {'schema_version':'knowledge-recommendation-v1','knowledge':hit,'analysis':None}
        # Similar tasks may reuse a proposal, but a different rubric/pass threshold
        # cannot borrow the old grades as if they were measured under new rules.
        source=experiment_root(hit['experiment']);rubrics=load_jsonl(source/'inputs/rubrics.jsonl')
        if export.rubric not in rubrics:
            return {'schema_version':'knowledge-recommendation-v1','knowledge':hit,'analysis':None,'reason':'rubric_requires_new_measurements'}
        analyst=selector or ModelSelector()
        row=analyst.analyse({'id':export.case['id'],'name':export.card['process']['name'],'experiment':str(source),'policy':export.policy},allow_synthetic=self.allow_synthetic)
        return {'schema_version':'knowledge-recommendation-v1','knowledge':hit,'analysis':row}
