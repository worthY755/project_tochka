"""python -m nir_eval.judge_agent --help"""
from __future__ import annotations
import argparse
from pathlib import Path
import sys

from .agent import JudgeAgent
from ..business.schema import ValidationError, canonical, digest, load_jsonl, strict_json


def main(argv=None):
    parser = argparse.ArgumentParser(description='Агент-судья Александры для Tochka')
    parser.add_argument('--card', required=True, help='Подтверждённая карточка process-analyst-v1')
    parser.add_argument('--responses', required=True, help='Ответы исполнителя в JSONL')
    parser.add_argument('--judge-config', help='Без настройки оценки будут unknown')
    parser.add_argument('--allow-remote-judge', action='store_true')
    parser.add_argument('--output', required=True, help='Новый каталог результатов')
    args = parser.parse_args(argv)
    try:
        card = strict_json(Path(args.card).read_text(encoding='utf-8'))
        responses = load_jsonl(args.responses)
        config = strict_json(Path(args.judge_config).read_text(encoding='utf-8')) if args.judge_config else None
        agent = JudgeAgent(config, allow_remote=args.allow_remote_judge)
        records = agent.assess_responses(card, responses)
        output = Path(args.output)
        output.mkdir(parents=True, exist_ok=False)
        manifest = {'agent_version': 'alexandra-judge-v1', 'state': 'running',
                    'task_card_sha256': digest(card), 'responses_sha256': digest(responses),
                    'config_sha256': digest(config), 'records': 0}
        def save_manifest():
            (output / 'manifest.json').write_text(canonical(manifest) + '\n', encoding='utf-8')
        save_manifest()
        counts = {}
        with (output / 'records.jsonl').open('x', encoding='utf-8') as stream:
            for row in records:
                stream.write(canonical(row) + '\n')
                stream.flush()
                counts[row['status']] = counts.get(row['status'], 0) + 1
                manifest['records'] += 1
                save_manifest()
        manifest.update(state='complete', counts=counts)
        save_manifest()
        print(canonical({'output': str(output), 'records': manifest['records'], 'counts': counts}))
        return 0
    except (ValidationError, OSError):
        print('Ошибка входных файлов, конфигурации или каталога вывода. Проверьте формат и новый путь.', file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
