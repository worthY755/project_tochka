"""TaskCard adapter around the existing, strictly validated business judge."""
from __future__ import annotations

from ..business.evaluation import evaluate
from ..business.providers import make_judge
from ..business.schema import (ValidationError, canonical, digest, fields, strict_json,
                               string, validate_case, validate_rubric, validate_response)
from ..business_selection import validate_business_policy

VERSION = 'alexandra-judge-v1'


def detached(value):
    try:
        return strict_json(canonical(value))
    except (TypeError, ValueError, RecursionError):
        raise ValidationError('Expected finite JSON data') from None


def task_card_inputs(value):
    """Accept process-analyst-v1 without requiring the analyst's optional package.

    This is a validated final card. Human approval is the upstream caller's
    responsibility; the format itself cannot prove who approved a card.
    Documents are included exactly once, in the same form as analyst export.
    """
    card = detached(value)
    fields(card, ('schema_version', 'process', 'case', 'rubric', 'policy', 'documents'))
    if card['schema_version'] != 'process-analyst-v1':
        raise ValidationError('Unsupported TaskCard schema version')
    fields(card['process'], ('name', 'goal'))
    string(card['process']['name'], 500)
    string(card['process']['goal'], 10_000)
    fields(card['case'], ('id', 'task', 'context', 'rubric_id'), ('reference',))
    validate_case(card['case'])
    validate_rubric(card['rubric'])
    if not {'critical_errors', 'pass_threshold'} <= card['rubric'].keys():
        raise ValidationError('TaskCard requires explicit errors and threshold')
    if any('weight' not in x for x in card['rubric']['criteria']):
        raise ValidationError('TaskCard requires explicit weights')
    policy_fields = {'min_mean_judge_score', 'min_judge_coverage', 'min_judge_pass_rate',
        'max_generation_error_rate', 'max_judge_critical_error_rate', 'min_tasks', 'objective',
        'max_mean_solver_latency_seconds', 'max_mean_total_latency_seconds', 'max_mean_cost_usd'}
    if not isinstance(card['policy'], dict) or set(card['policy']) != policy_fields:
        raise ValidationError('TaskCard requires all explicit policy fields')
    validate_business_policy(card['policy'])
    documents = card['documents']
    if not isinstance(documents, list) or len(documents) > 20:
        raise ValidationError('Expected at most 20 documents')
    names = set()
    for document in documents:
        fields(document, ('name', 'text'))
        string(document['name'], 200)
        string(document['text'], 200_000)
        if document['name'] in names:
            raise ValidationError('Duplicate document name')
        names.add(document['name'])
    case = card['case']
    parts = [case['context']] if case['context'] else []
    parts += ['Документ: ' + d['name'] + '\n' + d['text'] for d in documents]
    case['context'] = '\n\n'.join(parts)
    validate_case(case)
    if case['rubric_id'] != card['rubric']['id']:
        raise ValidationError('Case and rubric IDs differ')
    return case, card['rubric']


class JudgeAgent:
    """One shared provider/budget for all answers in a session.

    Criterion scores, rationales and critical error detection come from the
    model. The inherited validator checks structure and literal evidence;
    code aggregates scores and applies the rubric threshold/critical veto.
    """
    def __init__(self, config=None, *, allow_remote=False):
        self._judge = make_judge(detached(config) if config is not None else None,
                                 allow_remote=allow_remote)

    def assess(self, case, rubric, candidate='', *, response_status='ok'):
        if not isinstance(response_status, str) or response_status not in {'ok', 'error', 'missing'}:
            raise ValidationError('Unsupported response status')
        case, rubric = detached(case), detached(rubric)
        validate_case(case)
        validate_rubric(rubric)
        if case['rubric_id'] != rubric['id']:
            raise ValidationError('Case and rubric IDs differ')
        string(candidate, nonempty=False)
        record = evaluate(case, rubric, candidate, self._judge,
                          response_status=response_status)
        record['agent_version'] = VERSION
        return record

    def assess_card(self, card, candidate='', *, response_status='ok'):
        case, rubric = task_card_inputs(card)
        row = self.assess(case, rubric, candidate, response_status=response_status)
        row['task_card_sha256'] = digest(card)
        return row

    def assess_responses(self, card, responses):
        """Validate the entire submitted batch before the first model call.

        Each submitted answer is retained, including generation errors. For
        multi-case matrices/absent configurations use Tochka's main runner.
        """
        case, rubric = task_card_inputs(card)
        card_hash = digest(card)
        if not isinstance(responses, list) or not 1 <= len(responses) <= 10_000:
            raise ValidationError('Expected 1–10000 responses')
        responses = detached(responses)
        seen = set()
        for response in responses:
            validate_response(response)
            if response['id'] != case['id']:
                raise ValidationError('Response references another case')
            key = (response['model'], response['configuration'], response.get('repetition', 0))
            if key in seen:
                raise ValidationError('Duplicate response')
            seen.add(key)
        # Return a generator only after eager validation of all rows.
        def records():
            for response in responses:
                row = self.assess(case, rubric, response.get('response', ''),
                                  response_status=response.get('status', 'ok'))
                row.update(model=response['model'], configuration=response['configuration'],
                           repetition=response.get('repetition', 0), task_card_sha256=card_hash,
                           response_provenance=response.get('provenance', 'user-supplied-unverified'))
                yield row
        return records()
