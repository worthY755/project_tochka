"""Additive card/search and record-from modes; legacy --processes stays intact."""
import argparse
from pathlib import Path
import sys

from .agent import ModelSelector
from .evidence import read
from .knowledge import KnowledgeBase,make_entry,experiment_root
from .embeddings import EmbeddingProvider
from ._files import append,rows
from ..agents.runner.card_adapter import load_export
from ..agents.common import write
from ..agents.orchestrator.transport import ToolCallingProvider
from ..native_backend import NativeProvider
from ..business.schema import ValidationError,fields,canonical,digest


class EnvironmentAnalysisProvider(ToolCallingProvider):
    generate=NativeProvider.generate


def main(argv=None):
    p=argparse.ArgumentParser(description='Выборщик: база знаний и гибридный поиск')
    p.add_argument('--card',help='Подтверждённый пятифайловый экспорт аналитика')
    p.add_argument('--knowledge',required=True,help='Каталог append-only базы')
    p.add_argument('--record-from',help='Завершённый эксперимент/запуск для записи знания')
    p.add_argument('--config',help='JSON: threshold, max_age_seconds, embeddings (необязательно), top_k, rrf_k')
    p.add_argument('--threshold',type=float,help='Явный BM25-порог для lexical-only; альтернатива --config')
    p.add_argument('--analyst-config');p.add_argument('--allow-remote',action='store_true')
    p.add_argument('--allow-synthetic',action='store_true');p.add_argument('--output')
    args=p.parse_args(argv)
    try:
        if bool(args.config)==(args.threshold is not None):raise ValidationError('Specify --config or explicit --threshold, exactly one')
        config=read(args.config) if args.config else {'threshold':args.threshold}
        fields(config,('threshold',),('embeddings','max_age_seconds','top_k','rrf_k'))
        source=experiment_root(args.record_from) if args.record_from else None
        card_path=args.card
        if not card_path and source:
            candidate=source.parent/'analyst-export'
            if candidate.is_dir():card_path=candidate
        if not card_path:raise ValidationError('--card required; cannot invent a TaskCard from legacy input files')
        export=load_export(card_path)
        output=Path(args.output).resolve() if args.output else None;root=Path(args.knowledge).resolve()
        if output:
            if output.exists():raise ValidationError('Output directory must be new')
            forbidden=[root,export.source]+([source] if source else [])
            if any(output==path or output.is_relative_to(path) or path.is_relative_to(output) for path in forbidden):
                raise ValidationError('Output must be separate from knowledge, card and source')
        elif not source:raise ValidationError('Search mode requires --output')
        if root==export.source or root.is_relative_to(export.source) or source and (root==source or root.is_relative_to(source)):
            raise ValidationError('Knowledge must be outside card/source artifacts')
        embedding_config=config.get('embeddings')
        provider=EmbeddingProvider(embedding_config,allow_remote=args.allow_remote,journal=root/'embedding_calls.jsonl') if embedding_config is not None else None
        kb=KnowledgeBase(root,threshold=config['threshold'],embedding_provider=provider,max_age_seconds=config.get('max_age_seconds'),
            record_experiment=source,card_export=export.source,allow_synthetic=args.allow_synthetic,
            top_k=config.get('top_k',20),rrf_k=config.get('rrf_k',60))
        analyst=ModelSelector();analysis_config=None
        if args.analyst_config:
            if source:raise ValidationError('record-from does not need a model analyst')
            analysis_config=read(args.analyst_config);fields(analysis_config,('provider','model'),('max_calls','max_tokens','output_mode'))
            analyst=ModelSelector(EnvironmentAnalysisProvider(analysis_config['provider'],allow_remote=args.allow_remote),analysis_config['model'],
                max_calls=analysis_config.get('max_calls',20),max_tokens=analysis_config.get('max_tokens',1024),output_mode=analysis_config.get('output_mode','schema'))
        # Verify the full record/source before writing the output or contacting APIs.
        entry=make_entry(export,source,allow_synthetic=args.allow_synthetic) if source else None
        if output:output.mkdir(parents=True,exist_ok=False)
        manifest={'schema_version':'dmitry-knowledge-v1','state':'running','card_sha256':digest(export.card),
                  'retrieval_config':config,'retrieval_config_sha256':digest(config),'analyst_config_sha256':digest(analysis_config),
                  'allow_synthetic':args.allow_synthetic,'calibrated':False,'max_age_seconds':config.get('max_age_seconds'),
                  'technical_defaults':{'top_k':config.get('top_k',20),'rrf_k':config.get('rrf_k',60)},
                  'mode':'record' if source else 'search'}
        if output:write(output/'manifest.json',manifest)
        try:
            if entry:
                kb.record(entry);result={'schema_version':'knowledge-record-result-v1','status':'recorded_or_already_present',
                    'source_experiment_sha256':entry['provenance']['source_experiment_sha256'],'evidence_kind':entry['provenance']['evidence_kind']}
            else:result=kb.search_and_recommend(export,selector=analyst)
            if output:
                write(output/'result.json',result)
                (output/'report.txt').write_text(result['analysis']['explanation'] if result.get('analysis') else canonical(result)+'\n',encoding='utf-8')
                for call in analyst.calls:append(output/'calls.jsonl',call)
                if not analyst.calls:(output/'calls.jsonl').touch(exist_ok=False)
                manifest.update(state='completed',result_sha256=digest(result),analyst_calls=len(analyst.calls),embedding_calls=provider.calls if provider else 0)
                write(output/'manifest.json',manifest)
        except BaseException as exc:
            if output:
                manifest.update(state='interrupted',failure_type=type(exc).__name__);write(output/'manifest.json',manifest)
            raise
        print(canonical({'status':result.get('status') or result.get('reason') or result['knowledge'].get('reason','hit'),
                         'output':str(output) if output else None,'calibrated':False,'embedding_calls':provider.calls if provider else 0,
                         'analyst_calls':len(analyst.calls)}))
        return 0
    except (ValidationError,OSError) as exc:
        print('Ошибка: '+(str(exc) if isinstance(exc,ValidationError) else 'Не удалось прочитать/создать файлы.'),file=sys.stderr);return 2
    except KeyboardInterrupt:
        print('Прервано. Расход отправленных API-запросов может быть неизвестен; журналы сохранены.',file=sys.stderr);return 130
