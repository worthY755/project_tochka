"""python -m nir_eval.model_selector --help"""
import argparse
from pathlib import Path
import sys

from .agent import ModelSelector
from .evidence import read
from ..business.schema import ValidationError, canonical, digest, fields
from ..providers import OpenAICompatibleProvider


def main(argv=None):
    arguments=list(sys.argv[1:] if argv is None else argv)
    if any(arg.split('=',1)[0] in {'--card','--knowledge','--record-from'} for arg in arguments):
        from .knowledge_cli import main as knowledge_main
        return knowledge_main(arguments)
    p = argparse.ArgumentParser(description='Агент выбора моделей Дмитрия')
    p.add_argument('--processes', required=True, help='JSON: processes с id/name/experiment/policy')
    p.add_argument('--analyst-config', help='API-подключение модели аналитика; без него анализ кодом')
    p.add_argument('--allow-remote', action='store_true')
    p.add_argument('--allow-synthetic', action='store_true', help='Только для явно помеченных тестовых данных')
    p.add_argument('--output', required=True, help='Новый каталог вне исходных экспериментов')
    args = p.parse_args(argv)
    try:
        spec_path = Path(args.processes).resolve();spec = read(spec_path)
        fields(spec, ('processes',));processes = spec['processes']
        if not isinstance(processes, list) or not 1 <= len(processes) <= 100:
            raise ValidationError('Expected 1–100 processes')
        preview = ModelSelector()
        for process in processes:
            preview.analyse(process, base=spec_path.parent, allow_synthetic=args.allow_synthetic)
        if len({x['id'] for x in processes}) != len(processes):
            raise ValidationError('Duplicate process ID')
        config = read(args.analyst_config) if args.analyst_config else None
        if config is not None:
            fields(config, ('provider', 'model'), ('max_calls','max_tokens','output_mode'))
            provider = OpenAICompatibleProvider(config['provider'], args.allow_remote)
            agent = ModelSelector(provider, config['model'], max_calls=config.get('max_calls',20),
                max_tokens=config.get('max_tokens',1024), output_mode=config.get('output_mode','schema'))
        else: agent = ModelSelector()
        output = Path(args.output).resolve()
        for process in processes:
            source = (spec_path.parent/process['experiment']).resolve()
            if output == source or output.is_relative_to(source):
                raise ValidationError('Output must be outside source experiments')
        output.mkdir(parents=True, exist_ok=False)
        manifest = {'schema_version':'dmitry-model-selector-v1','state':'running',
            'processes_sha256':digest(spec),'analyst_config_sha256':digest(config),'completed_processes':0}
        def save():
            (output/'manifest.json').write_text(canonical(manifest)+'\n', encoding='utf-8')
            (output/'calls.jsonl').write_text(''.join(canonical(c)+'\n' for c in agent.calls), encoding='utf-8')
        save()
        with (output/'recommendations.jsonl').open('x',encoding='utf-8') as stream, (output/'report.txt').open('x',encoding='utf-8') as report:
            for process in processes:
                row = agent.analyse(process, base=spec_path.parent, allow_synthetic=args.allow_synthetic)
                stream.write(canonical(row)+'\n');stream.flush()
                report.write(row['explanation']+'\n');report.flush()
                manifest['completed_processes'] += 1;save()
        manifest['state'] = 'complete';save()
        print(canonical({'output':str(output),'processes':len(processes),'model_calls':len(agent.calls)}))
        return 0
    except (ValidationError, OSError):
        print('Ошибка входных данных, конфигурации или выходного пути. Проверьте формат и новый каталог.',file=sys.stderr)
        return 2


if __name__ == '__main__': raise SystemExit(main())
