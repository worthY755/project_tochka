"""Only the selector interface and append-only sink; no retrieval implementation."""
from pathlib import Path
from datetime import datetime
import re
from typing import Protocol, TypedDict
from ..common import append, read
from ...business.schema import ValidationError, fields, string, number, canonical
from ...business_selection import validate_business_policy

def fingerprint(value):
    if not isinstance(value,str) or not re.fullmatch('[0-9a-f]{64}',value):raise ValidationError('Expected sha256 fingerprint')


def validate_search_result(result):
    if not isinstance(result,dict):raise ValidationError('Invalid selector result')
    if 'reason' in result:
        fields(result,('reason',));string(result['reason'],200)
    else:
        if not {'experiment','entry_sha256','coverage','freshness'}<=result.keys():raise ValidationError('CacheHit needs measured source, coverage and freshness')
        string(result['experiment'],4096);fingerprint(result['entry_sha256'])
        if result['coverage'] is not None:number(result['coverage'],0,1)
    canonical(result)
    return result

KnowledgeHit=TypedDict('KnowledgeHit',{'experiment':str,'entry_sha256':str,'card_sha256_записи':str,
    'similarity':float | None,'retrieval_method':str,'coverage':float | None,'freshness':object,
    'threshold':float | None,'calibrated':bool},total=False)
class KnowledgeMiss(TypedDict):
    reason: str
class KnowledgeEntry(TypedDict):
    schema_version: str
    card_sha256: str
    process_name: str
    case_ids: list[str]
    similarity_key: dict
    policy: dict
    winner: dict | None
    per_config_stats: list | None
    coverage: float | None
    provenance: dict
    recorded_at_utc: str

class KnowledgeBase(Protocol):
    def search(self, card_ref: dict) -> KnowledgeHit | KnowledgeMiss: ...
    def record(self, entry: KnowledgeEntry) -> None: ...


def validate_entry(entry):
    fields(entry,('schema_version','card_sha256','process_name','case_ids','similarity_key','policy',
                  'winner','per_config_stats','coverage','provenance','recorded_at_utc'))
    if entry['schema_version']!='knowledge-entry-v1':
        raise ValidationError('Invalid knowledge entry')
    fingerprint(entry['card_sha256']);string(entry['process_name'],500)
    if not isinstance(entry['case_ids'],list) or not entry['case_ids']:raise ValidationError('Knowledge requires explicit case IDs')
    for name in entry['case_ids']:string(name,120)
    if not isinstance(entry['similarity_key'],dict):raise ValidationError('Knowledge requires similarity key')
    validate_business_policy(entry['policy'])
    if entry['winner'] is not None:
        fields(entry['winner'],('model','configuration'))
        for value in entry['winner'].values():string(value,200)
    if entry['per_config_stats'] is not None and not isinstance(entry['per_config_stats'],list):raise ValidationError('Knowledge aggregates must be list or null')
    if entry['coverage'] is not None:number(entry['coverage'],0,1)
    if not isinstance(entry['provenance'],dict) or 'selection_sha256' not in entry['provenance']:
        raise ValidationError('Knowledge requires a completed selection fingerprint')
    fingerprint(entry['provenance']['selection_sha256'])
    try:
        if datetime.fromisoformat(entry['recorded_at_utc']).tzinfo is None:raise ValueError()
    except (ValueError,TypeError):raise ValidationError('Knowledge timestamp requires timezone') from None
    canonical(entry)
    return entry


class JsonlKnowledgeStore:
    def __init__(self,path):self.path=Path(path)
    def record(self,entry):
        validate_entry(entry)
        # The directory belongs to a fresh orchestration run; never truncate.
        append(self.path,entry)


class EmptyKnowledgeBase:
    def __init__(self,store=None):self.store=store
    def search(self,card_ref):return {'reason':'empty_base'}
    def record(self,entry):
        validate_entry(entry)
        if self.store:self.store.record(entry)
