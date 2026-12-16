"""Run with python -m nir_eval.process_analyst; existing entry points are untouched."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

from ..business.schema import ValidationError
from ..providers import OpenAICompatibleProvider
from .agent import Analyst, AnalystError


def main(argv=None):
    parser = argparse.ArgumentParser(description='Аналитик процессов Tochka без RAG')
    parser.add_argument('--base-url', required=True, help='Адрес OpenAI-compatible API')
    parser.add_argument('--model', required=True, help='ID модели вашего API')
    parser.add_argument('--api-key-env', default='TOCHKA_ANALYST_API_KEY')
    parser.add_argument('--allow-remote', action='store_true', help='Разрешить отправку диалога и документов во внешний API')
    parser.add_argument('--output', type=Path, required=True, help='Новая папка для подтверждённой карточки')
    parser.add_argument('--document', type=Path, action='append', default=[], help='Явно переданный UTF-8 текст; можно повторять')
    parser.add_argument('--max-calls', type=int, default=12)
    parser.add_argument('--max-tokens', type=int, default=4096)
    parser.add_argument('--timeout', type=float, default=240)
    parser.add_argument('--output-mode', choices=['json', 'schema', 'prompt'], default='json',
                        help='json — JSON mode; schema — если API поддерживает JSON Schema; prompt — только инструкция')
    args = parser.parse_args(argv)
    try:
        if args.output.exists() or not args.output.parent.is_dir():
            raise ValidationError('Нужна новая папка внутри существующей родительской папки.')
        documents = []
        for path in args.document:
            if path.stat().st_size > 200_000:
                raise ValidationError('Документ превышает лимит 200 КБ.')
            documents.append({'name': path.name, 'text': path.read_text(encoding='utf-8')})
        # Validate all local arguments before resolving credentials or creating a provider.
        analyst = Analyst(None, args.model, documents=documents,
                          max_calls=args.max_calls, max_tokens=args.max_tokens, output_mode=args.output_mode)
        analyst._messages([])
        provider = OpenAICompatibleProvider({
            'type': 'openai-compatible', 'base_url': args.base_url,
            'api_key_env': args.api_key_env, 'timeout_seconds': args.timeout,
        }, allow_remote=args.allow_remote)
        analyst.provider = provider
        print('Аналитик процессов. Опишите задачу, её цель и известные требования.')
        print('Команды: /confirm — подтвердить показанную карточку; /retry — повторить неудачный запрос; /exit — выйти.')
        print('API: ' + args.base_url + '; модель: ' + args.model)
        latest = None
        while True:
            text = input('\nВы: ').strip()
            if text == '/exit':
                return 0
            if not text:
                continue
            try:
                if text == '/confirm':
                    analyst.confirm(latest.review_id if latest else None)
                    result = analyst.export(args.output)
                    print('Подтверждённая карточка сохранена: ' + str(result.resolve()))
                    return 0
                latest = analyst.retry() if text == '/retry' else analyst.turn(text)
                print('\nАналитик: ' + latest.message)
                for question in latest.questions:
                    print('• ' + question)
                if latest.review:
                    print('\n' + latest.review)
                    print('Введите /confirm или напишите исправления.')
            except AnalystError as error:
                latest = None
                print(str(error), file=sys.stderr)
                if len(analyst.calls) >= analyst.max_calls:
                    return 1
    except (ValidationError, OSError, UnicodeError, ValueError):
        print('Не удалось подготовить или сохранить анализ. Проверьте параметры, доступ к файлам и настройку API.', file=sys.stderr)
        return 1
    except (EOFError, KeyboardInterrupt):
        print('\nДиалог завершён. Неподтверждённая карточка не передана.')
        return 0


if __name__ == '__main__':
    raise SystemExit(main())
