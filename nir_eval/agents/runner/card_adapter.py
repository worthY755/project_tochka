"""Read and validate the analyst's five-file export before any provider call."""
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from ...process_analyst.schema import validate_card,solver_case
from ...business.schema import ValidationError,canonical,digest,load_jsonl
from ..common import read,copy_json

@dataclass(frozen=True)
class ConfirmedExport:
    source: Path
    card: dict
    case: dict
    rubric: dict
    policy: dict
    confirmation: dict

    def card_ref(self):
        return {'schema_version':self.card['schema_version'],'card_sha256':digest(self.card),
                'process':self.card['process'],'case_ids':[self.case['id']]}

    def similarity_key(self):
        return {'task':self.card['case']['task'],'context':self.card['case']['context'],
                'documents':self.card['documents'],'criteria':self.rubric['criteria'],
                'critical_errors':self.rubric['critical_errors'],'role':'solver'}


def load_export(directory):
    root=Path(directory).resolve();card=validate_card(read(root/'task_card.json'))
    confirmation=read(root/'confirmation.json')
    if not isinstance(confirmation,dict) or confirmation.get('card_sha256')!=digest(card):
        raise ValidationError('Card is not confirmed or changed after confirmation')
    try:
        stamp=datetime.fromisoformat(confirmation['confirmed_at_utc'])
        if stamp.tzinfo is None:raise ValueError()
    except (KeyError,ValueError,TypeError):raise ValidationError('Confirmation needs a timezone-aware timestamp') from None
    case=solver_case(card)
    if load_jsonl(root/'cases.jsonl')!=[case] or load_jsonl(root/'rubrics.jsonl')!=[card['rubric']] or read(root/'policy.json')!=card['policy']:
        raise ValidationError('Exported task/rubric/policy differs from confirmed TaskCard')
    return ConfirmedExport(root,card,case,card['rubric'],copy_json(card['policy']),confirmation)
