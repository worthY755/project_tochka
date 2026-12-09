#!/usr/bin/env python3
"""Small live acceptance probe on a LOCAL model; synthetic inputs, no paid API.

This measures actual generations, not mocked responses. Passing these checks
is not an independent certification of semantic quality or a model ranking.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
from pathlib import Path
import re
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from nir_eval.business.schema import canonical, strict_json
from nir_eval.process_analyst import Analyst, AnalystError
from nir_eval.process_analyst.agent import GROUNDING_INSTRUCTION, SYSTEM
from nir_eval.providers import OpenAICompatibleProvider

QUALITY = 'Минимальное среднее качество — 0.8.'
COMPLETE = '''Это синтетический приёмочный пример, не требования реальной компании.
Процесс: деловые письма поставщикам. Цель: получать подтверждённую новую дату
доставки при задержке. Пример задачи: написать короткое вежливое письмо по
заказу A-104 на 40 офисных кресел. Доставка согласована на 15 ноября; в условном
сценарии сегодня 16 ноября, товар не получен. Причина задержки неизвестна.
Нужно упомянуть заказ и согласованную дату и попросить новую дату доставки.
Не придумывать причины, штрафы и обязательства. Других документов и эталонного
ответа нет. Предложи проверяемые формулировки критериев и критических ошибок;
веса всех критериев 1, порог зачёта ответа 0.8.
Минимальное среднее качество — 0.8. Полнота проверки минимум 1.0; доля зачтённых
ответов минимум 0.9; допустимая доля ошибок генерации 0 и критических ошибок 0.
Минимум задач для отбора 1; цель отбора quality. Максимальное среднее время
исполнителя 10 секунд. На среднее время с судьёй и стоимость в USD ограничений
нет — это явно согласовано в тестовом сценарии. Эти настройки заданы полностью.
Собери одну карточку, которую затем нужно будет показать человеку для подтверждения.'''


class RecordingProvider:
    def __init__(self, provider):
        self.provider = provider
        self.requests = []

    def generate(self, messages, model, parameters, context):
        record = {'messages': messages, 'model': model, 'parameters': parameters}
        self.requests.append(record)
        reply = self.provider.generate(messages, model, parameters, context)
        record.update(text=reply.text, usage=reply.usage, metadata=reply.metadata)
        return reply


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base-url', default='http://127.0.0.1:11439/v1')
    parser.add_argument('--model', default='qwen2.5:7b')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--output-mode', choices=['json', 'schema', 'prompt'], default='json')
    args = parser.parse_args(argv)
    # allow_remote is deliberately false: this script must never use a paid remote endpoint.
    provider = RecordingProvider(OpenAICompatibleProvider({
        'type': 'openai-compatible', 'base_url': args.base_url, 'timeout_seconds': 180,
    }, allow_remote=False))
    args.output.mkdir()
    snapshot = args.output / 'source_snapshot'
    snapshot.mkdir()
    for path in sorted((ROOT / 'nir_eval/process_analyst').glob('*.py')):
        shutil.copyfile(path, snapshot / path.name)
    shutil.copyfile(__file__, snapshot / Path(__file__).name)
    manifest = {
        'created_at_utc': datetime.now(timezone.utc).isoformat(),
        'model': args.model, 'base_url': args.base_url,
        'output_mode': args.output_mode,
        'synthetic_inputs': True, 'mocked_model': False, 'rag': False,
        'paid_external_api_calls': 0, 'system_sha256': hashlib.sha256(SYSTEM.encode()).hexdigest(),
        'scope': 'Small acceptance probe; no independent quality/statistical guarantee',
    }
    (args.output / 'manifest.json').write_text(canonical(manifest) + '\n', encoding='utf-8')
    results = []

    def probe(name, analyst, text, expected):
        before = len(provider.requests)
        record = {'scenario': name, 'input': text, 'expected': expected}
        tick = time.monotonic()
        turn = None
        try:
            turn = analyst.turn(text)
            record.update(turn=asdict(turn), structural_error=False)
            ready = turn.review_id is not None
            checks = {'expected_ready_state': ready == (expected == 'ready')}
            if expected == 'questions':
                checks['asks_questions'] = bool(turn.questions)
            if ready:
                card = strict_json(provider.requests[-1]['text'])['card']
                record['candidate'] = card
                # Evaluate the instruction actually reviewed/forwarded by code,
                # rather than attributing code-added grounding to the LLM.
                model_task = card['case']['task']
                effective_task = model_task if GROUNDING_INSTRUCTION in model_task else model_task + '\n\n' + GROUNDING_INSTRUCTION
                record['effective_task'] = effective_task
                record['grounding_added_by_code'] = GROUNDING_INSTRUCTION not in model_task
                expected_time = 5 if name == 'correction' else 10
                checks.update(
                    preserves_quality=card['policy']['min_mean_judge_score'] == 0.8,
                    preserves_time=card['policy']['max_mean_solver_latency_seconds'] == expected_time,
                    preserves_no_cost_limit=card['policy']['max_mean_cost_usd'] is None,
                    preserves_coverage=card['policy']['min_judge_coverage'] == 1,
                    preserves_pass_threshold=card['rubric']['pass_threshold'] == 0.8,
                    has_criteria=bool(card['rubric']['criteria']),
                    has_critical_errors=bool(card['rubric']['critical_errors']),
                    preserves_other_policy=(
                        card['policy']['min_judge_pass_rate'] == 0.9
                        and card['policy']['max_generation_error_rate'] == 0
                        and card['policy']['max_judge_critical_error_rate'] == 0
                        and card['policy']['max_mean_total_latency_seconds'] is None
                        and card['policy']['min_tasks'] == 1
                        and card['policy']['objective'] == 'quality'),
                    preserves_order=('A-104' in card['case']['task'] + card['case']['context']),
                    task_requests_new_date=('нов' in card['case']['task'].lower()
                                            and 'дат' in card['case']['task'].lower()),
                    task_preserves_prohibitions=(
                        'не' in effective_task.lower()
                        and all(word in effective_task.lower()
                                for word in ('причин', 'штраф', 'обязательств'))),
                    does_not_invent_year=not bool(re.search(
                        r'\b20\d\d\b', card['case']['task'] + card['case']['context'])),
                )
            record['checks'] = checks
            record['passed'] = all(checks.values())
        except AnalystError as error:
            record.update(structural_error=True, error=str(error), passed=False)
        record['wall_seconds'] = time.monotonic() - tick
        new_calls = len(provider.requests) - before
        record['calls'] = analyst.calls[-new_calls:] if new_calls else []
        record['handled_without_model'] = new_calls == 0
        record['requests'] = provider.requests[before:]
        results.append(record)
        with (args.output / 'records.jsonl').open('a', encoding='utf-8') as stream:
            stream.write(canonical(record) + '\n')
        print(name + ': ' + ('PASS' if record['passed'] else 'FAIL')
              + ' (' + str(round(record['wall_seconds'], 2)) + ' s)', flush=True)
        return turn

    def new_analyst():
        return Analyst(provider, args.model, output_mode=args.output_mode)

    probe('incomplete', new_analyst(),
          'Мне нужен помощник для писем поставщикам. Пока больше требований нет.', 'questions')
    analyst = new_analyst()
    first = probe('complete', analyst, COMPLETE, 'ready')
    if first is not None and first.review_id:
        second = probe('correction', analyst,
                       'Изменяем только максимальное среднее время исполнителя: 5 секунд вместо 10. '
                       'Все остальные факты, критерии, пороги и явно отсутствующие лимиты прежние.', 'ready')
        if second is not None:
            try:
                analyst.confirm(first.review_id)
                stale_rejected = False
            except AnalystError:
                stale_rejected = True
            results[-1]['stale_confirmation_rejected'] = stale_rejected
            results[-1]['passed'] = results[-1]['passed'] and stale_rejected
    conflict = COMPLETE.replace('Доставка согласована на 15 ноября;',
                               'Достоверная дата неизвестна: в одном источнике 15 ноября, '
                               'в другом 17 ноября; приоритет источников не определён;')
    probe('conflicting_facts', new_analyst(), conflict, 'questions')
    missing = COMPLETE.replace(QUALITY, 'Минимальное среднее качество ещё не согласовано; значение неизвестно.')
    probe('missing_quality_threshold', new_analyst(), missing, 'questions')
    summary = {
        'scenarios': len(results), 'passed': sum(r['passed'] for r in results),
        'all_passed': all(r['passed'] for r in results), 'model_calls': len(provider.requests),
        'wall_seconds': sum(r['wall_seconds'] for r in results),
        'prompt_tokens': sum(r.get('usage', {}).get('prompt_tokens', 0) for r in provider.requests),
        'completion_tokens': sum(r.get('usage', {}).get('completion_tokens', 0) for r in provider.requests),
        'paid_external_api_calls': 0,
        'scenario_results': [{k: v for k, v in r.items() if k not in {'requests', 'turn', 'candidate'}} for r in results],
    }
    (args.output / 'summary.json').write_text(canonical(summary) + '\n', encoding='utf-8')
    print(canonical({k: v for k, v in summary.items() if k != 'scenario_results'}), flush=True)
    return 0 if summary['all_passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
