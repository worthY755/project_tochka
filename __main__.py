"""Judge evaluation, human calibration, and immutable resume."""
import argparse
from pathlib import Path
import sys

from .agent import JudgeAgent
from .runs import jobs_for_responses, execute, load_run, resume_plan, read, write, evaluate_run
from .calibration import calibrate, require_admission, prepare_labels, prepare_policy, finalize
from ..business.schema import ValidationError, canonical, load_jsonl


def main(argv=None):
    p=argparse.ArgumentParser(description='Агент-судья Александры: калибровка и resume')
    sub=p.add_subparsers(dest='command')
    evaluate=sub.add_parser('evaluate',help='Оценивание только с допуском либо явной диагностикой')
    evaluate.add_argument('--card',required=True);evaluate.add_argument('--responses',required=True)
    evaluate.add_argument('--admission-run');evaluate.add_argument('--uncalibrated',action='store_true',help='Только диагностика; модель остаётся непринятой')
    calibration=sub.add_parser('calibrate',help='Проверить судью на человеческой разметке')
    calibration.add_argument('--labels',required=True);calibration.add_argument('--acceptance-policy',required=True)
    template=sub.add_parser('prepare-labels',help='Создать незаполненные шаблоны, без запросов к модели')
    template.add_argument('--card',required=True);template.add_argument('--responses',required=True);template.add_argument('--output',required=True)
    resume=sub.add_parser('resume',help='Продолжить прерванный запуск в новой папке')
    resume.add_argument('--source',required=True);resume.add_argument('--output');resume.add_argument('--plan-only',action='store_true')
    resume.add_argument('--retry-uncertain',action='store_true');resume.add_argument('--retry-failed',action='store_true')
    resume.add_argument('--additional-calls',type=int,default=0);resume.add_argument('--allow-remote-judge',action='store_true')
    for parser in [evaluate,calibration]:
        parser.add_argument('--judge-config');parser.add_argument('--output',required=True);parser.add_argument('--allow-remote-judge',action='store_true')
    args_list=list(sys.argv[1:] if argv is None else argv)
    # Backward-compatible flags, now with the admission gate.
    if args_list and args_list[0].startswith('--') and args_list[0] not in ['--help','-h']:args_list.insert(0,'evaluate')
    args=p.parse_args(args_list)
    try:
        if args.command=='prepare-labels':
            card=read(args.card);responses=load_jsonl(args.responses);labels=prepare_labels(card,responses)
            if not labels:raise ValidationError('No candidate answers for annotation')
            out=Path(args.output);out.mkdir(parents=True,exist_ok=False)
            (out/'labels.template.jsonl').write_text(''.join(canonical(x)+'\n' for x in labels),encoding='utf-8')
            write(out/'acceptance-policy.template.json',prepare_policy())
            print('Созданы шаблоны. Они не являются готовой человеческой разметкой.');return 0
        if args.command=='resume':
            plan=resume_plan(args.source,retry_failed=args.retry_failed)
            if args.plan_only:print(canonical(plan));return 0
            if not args.output:raise ValidationError('--output is required for resume')
            source=load_run(args.source);context=source['context']
            m=execute(source['jobs'],source['config'],args.output,context=context,source=args.source,
                retry_uncertain=args.retry_uncertain,retry_failed=args.retry_failed,additional_calls=args.additional_calls,
                allow_remote=args.allow_remote_judge)
            if context.get('mode')=='calibration':
                result=finalize(args.output);print(canonical(result))
                return 0 if result['status']=='accepted' else 3
            else:print(canonical({'state':m['state'],'records':m['completed_jobs'],'reused':m['reused_jobs']}))
            return 0 if m['state']=='complete' else 3
        if args.command not in ['evaluate','calibrate']:p.print_help();return 0
        config=read(args.judge_config) if args.judge_config else {'type':'disabled'}
        if not isinstance(config,dict):raise ValidationError('Expected a judge configuration object')
        if args.command=='calibrate':
            if config.get('type')=='disabled':raise ValidationError('Configure a real judge before calibration')
            result=calibrate(load_jsonl(args.labels),read(args.acceptance_policy),config,args.output,allow_remote=args.allow_remote_judge)
            print(canonical(result));return 0 if result['status']=='accepted' else 3
        card=read(args.card);responses=load_jsonl(args.responses)
        m=evaluate_run(card,responses,config,args.output,admission_run=args.admission_run,
            uncalibrated=args.uncalibrated,allow_remote=args.allow_remote_judge)
        print(canonical({'output':args.output,'state':m['state'],'records':m['completed_jobs']}))
        return 0 if m['state']=='complete' else 3
    except (ValidationError,OSError) as exc:
        # Controlled validation errors contain no response text or credentials.
        message=str(exc) if isinstance(exc,ValidationError) else 'Не удалось прочитать или создать файлы.'
        print('Ошибка: '+message,file=sys.stderr);return 2


if __name__=='__main__':raise SystemExit(main())
