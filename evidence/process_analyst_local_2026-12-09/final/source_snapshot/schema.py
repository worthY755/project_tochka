"""Versioned TaskCard contract, using the existing business validators."""
from __future__ import annotations

from typing import TypedDict

from ..business.schema import (ValidationError, canonical, fields, strict_json,
                               string, validate_case, validate_rubric)
from ..business_selection import validate_business_policy

CARD_VERSION = 'process-analyst-v1'
POLICY_FIELDS = (
    'min_mean_judge_score', 'min_judge_coverage', 'min_judge_pass_rate',
    'max_generation_error_rate', 'max_judge_critical_error_rate', 'min_tasks',
    'objective', 'max_mean_solver_latency_seconds',
    'max_mean_total_latency_seconds', 'max_mean_cost_usd',
)


class Process(TypedDict):
    name: str
    goal: str


class Document(TypedDict):
    name: str
    text: str


class TaskCard(TypedDict):
    schema_version: str
    process: Process
    case: dict
    rubric: dict
    policy: dict
    documents: list[Document]


def response_schema():
    """Optional API generation constraint; runtime validators remain authoritative."""
    def obj(properties, required=None):
        return {'type': 'object', 'properties': properties,
                'required': list(properties) if required is None else required,
                'additionalProperties': False}

    text = {'type': 'string', 'minLength': 1}
    ident = {'type': 'string', 'pattern': '^[A-Za-z0-9_.:-]{1,120}$'}
    fraction = {'type': 'number', 'minimum': 0, 'maximum': 1}
    nullable_fraction = {'anyOf': [fraction, {'type': 'null'}]}
    limit = {'anyOf': [{'type': 'number', 'minimum': 0}, {'type': 'null'}]}
    criterion = obj({'id': ident, 'description': text,
                     'weight': {'type': 'number', 'minimum': .001, 'maximum': 1000}})
    critical = obj({'id': ident, 'description': text})
    policy = obj({
        **{key: fraction for key in ('min_mean_judge_score', 'min_judge_coverage',
                                     'max_generation_error_rate', 'max_judge_critical_error_rate')},
        'min_judge_pass_rate': nullable_fraction,
        'min_tasks': {'type': 'integer', 'minimum': 1}, 'objective': {'enum': ['quality']},
        **{key: limit for key in ('max_mean_solver_latency_seconds',
                                 'max_mean_total_latency_seconds', 'max_mean_cost_usd')},
    })
    case = obj({'id': ident, 'task': text, 'context': {'type': 'string'},
                'rubric_id': ident, 'reference': {'type': 'string'}},
               ['id', 'task', 'context', 'rubric_id'])
    rubric = obj({'id': ident,
                  'criteria': {'type': 'array', 'minItems': 1, 'maxItems': 40, 'items': criterion},
                  'critical_errors': {'type': 'array', 'maxItems': 40, 'items': critical},
                  'pass_threshold': fraction})
    card = obj({'process': obj({'name': text, 'goal': text}),
                'case': case, 'rubric': rubric, 'policy': policy})
    ask = obj({'message': text,
               'questions': {'type': 'array', 'minItems': 1, 'maxItems': 3, 'items': text},
               'card': {'type': 'null'}})
    review = obj({'message': text,
                  'questions': {'type': 'array', 'maxItems': 0, 'items': text},
                  'card': card})
    return {'oneOf': [ask, review]}


def copy_json(value):
    """Copy without preserving references to mutable caller/model data."""
    try:
        return strict_json(canonical(value))
    except (TypeError, ValueError, RecursionError):
        raise ValidationError('Expected finite JSON-compatible data') from None


def validate_documents(documents):
    if not isinstance(documents, list) or len(documents) > 20:
        raise ValidationError('Expected at most 20 explicit text documents')
    names = set()
    for document in documents:
        fields(document, ('name', 'text'))
        string(document['name'], 200)
        string(document['text'], 200_000)
        if document['name'] in names:
            raise ValidationError('Document names must be unique')
        names.add(document['name'])
    return documents


def validate_card(value) -> TaskCard:
    """Return a detached, normalized card. No business threshold is invented."""
    card = copy_json(value)
    fields(card, ('schema_version', 'process', 'case', 'rubric', 'policy', 'documents'))
    if card['schema_version'] != CARD_VERSION:
        raise ValidationError('Unsupported TaskCard schema version')
    fields(card['process'], ('name', 'goal'))
    string(card['process']['name'], 500)
    string(card['process']['goal'], 10_000)
    fields(card['case'], ('id', 'task', 'context', 'rubric_id'), ('reference',))
    validate_case(card['case'])
    validate_rubric(card['rubric'])
    # The legacy validator supplies defaults; an analyst must expose these choices.
    if not {'critical_errors', 'pass_threshold'} <= card['rubric'].keys():
        raise ValidationError('Explicit critical_errors and pass_threshold required')
    for criterion in card['rubric']['criteria']:
        if 'weight' not in criterion:
            raise ValidationError('Explicit criterion weight required')
    if card['case']['rubric_id'] != card['rubric']['id']:
        raise ValidationError('Case must reference its TaskCard rubric')
    if not isinstance(card['policy'], dict) or set(card['policy']) != set(POLICY_FIELDS):
        raise ValidationError('Every policy choice must be explicit, including null limits')
    card['policy'] = validate_business_policy(card['policy'])
    validate_documents(card['documents'])
    return card


def solver_case(value):
    """Adapt to the existing solver/judge case format; documents are included once."""
    card = validate_card(value)
    case = card['case']
    parts = [case['context']] if case['context'] else []
    parts += ['Документ: ' + d['name'] + '\n' + d['text'] for d in card['documents']]
    case['context'] = '\n\n'.join(parts)
    validate_case(case)
    return case


def render_review(value):
    """Human review is rendered by code, never just a model's approval message."""
    card = validate_card(value)
    case, rubric, policy = card['case'], card['rubric'], card['policy']
    lines = [
        'КАРТОЧКА ДЛЯ ПОДТВЕРЖДЕНИЯ',
        'Процесс: ' + card['process']['name'],
        'Цель: ' + card['process']['goal'],
        'Задача: ' + case['task'], 'Контекст: ' + (case['context'] or '(пустой)'),
        'Эталон: ' + (case.get('reference') or '(не задан)'),
        'Критерии качества (включая предложения аналитика):',
    ]
    if rubric.get('description'):
        lines.append('Описание рубрики: ' + rubric['description'])
    for criterion in rubric['criteria']:
        lines.append('  ' + criterion['id'] + ': ' + criterion['description']
                     + ' (вес ' + str(criterion['weight']) + ')')
    lines.append('Критические ошибки:')
    lines += ['  ' + e['id'] + ': ' + e['description'] for e in rubric['critical_errors']]
    if not rubric['critical_errors']:
        lines.append('  Не заданы — это тоже требует подтверждения.')
    lines.append('Порог зачёта ответа: ' + str(rubric['pass_threshold'] * 100) + '%')
    percent_labels = {
        'min_mean_judge_score': 'Минимальное среднее качество',
        'min_judge_coverage': 'Минимальная полнота проверки',
        'min_judge_pass_rate': 'Минимальная доля зачтённых ответов',
        'max_generation_error_rate': 'Максимальная доля ошибок генерации',
        'max_judge_critical_error_rate': 'Максимальная доля критических ошибок',
    }
    for key, label in percent_labels.items():
        val = policy[key]
        lines.append(label + ': ' + ('без ограничения' if val is None else str(val * 100) + '%'))
    for key, label in (
        ('max_mean_solver_latency_seconds', 'Среднее время исполнителя, секунд'),
        ('max_mean_total_latency_seconds', 'Среднее время с судьёй, секунд'),
        ('max_mean_cost_usd', 'Средняя стоимость с судьёй, USD'),
    ):
        lines.append(label + ': ' + ('без ограничения' if policy[key] is None else str(policy[key])))
    lines += ['Минимальное число задач для отбора: ' + str(policy['min_tasks']),
              'Цель отбора: максимальное качество среди допустимых конфигураций.']
    lines.append('Документы: ' + (', '.join(d['name'] for d in card['documents']) or '(нет)'))
    lines.append('Подтверждение относится ко всей карточке; можно сначала внести правки.')
    return '\n'.join(lines)
