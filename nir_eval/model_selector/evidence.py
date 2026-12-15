"""Read only completed experiments, linking source inputs to every judgement."""
from pathlib import Path

from ..business.schema import ValidationError, digest, strict_json, import_inputs, canonical, load_jsonl
from ..business.running import sha, load_solver_config, load_judge_config
from ..business.evaluation import parse_judgement
from ..business_selection import load_business_evidence, validate_business_policy
from ..experiment import compare_runs

POLICY_FIELDS = {'min_mean_judge_score', 'min_judge_coverage', 'min_judge_pass_rate',
    'max_generation_error_rate', 'max_judge_critical_error_rate', 'min_tasks', 'objective',
    'max_mean_solver_latency_seconds', 'max_mean_total_latency_seconds', 'max_mean_cost_usd'}


def policy(value):
    if not isinstance(value, dict) or set(value) != POLICY_FIELDS:
        raise ValidationError('All policy fields must be explicit, including null limits')
    return validate_business_policy(value)


def read(path):
    return strict_json(Path(path).read_text(encoding='utf-8'))


def filename(value):
    if not isinstance(value, str) or not value or value in {'.', '..'} or Path(value).name != value:
        raise ValidationError('Expected plain filename')
    return value


def child(root, name):
    path = (root/filename(name)).resolve()
    if path.parent != root.resolve():
        raise ValidationError('Source path escapes experiment')
    return path


def verified_comparison(experiment, requested_policy, *, allow_synthetic=False):
    """No calls and no writes. Hashes prove consistency, not source authenticity."""
    p = policy(requested_policy)
    root = Path(experiment).resolve()
    manifest_path = root/'experiment-manifest.json'
    manifest = read(manifest_path)
    if manifest.get('state') != 'completed':
        raise ValidationError('Experiment must be completed')
    synthetic = manifest.get('evidence_kind') == 'synthetic-fixture-not-model-results'
    if synthetic and not allow_synthetic:
        raise ValidationError('Synthetic fixtures require explicit test mode')
    runs = manifest.get('runs')
    planned = manifest.get('planned_runs')
    if (not isinstance(runs, list) or not runs or not isinstance(planned, list)
            or any(not isinstance(x, str) for x in runs + planned)
            or len(set(runs)) != len(runs) or len(set(planned)) != len(planned)
            or set(runs) != set(planned)):
        raise ValidationError('Incomplete experiment run plan')
    paths = [child(root, x) for x in runs]
    hashes = manifest.get('input_hashes')
    if not isinstance(hashes, dict) or not {'experiment.json', 'cases.jsonl', 'rubrics.jsonl'} <= hashes.keys():
        raise ValidationError('Missing source input hashes')
    inputs = root/'inputs'
    for name, expected in hashes.items():
        if sha(child(inputs, name)) != expected:
            raise ValidationError('Source input fingerprint mismatch')
    cfg = read(inputs/'experiment.json')
    solvers = cfg.get('solvers'); judge_name = filename(cfg.get('judge'))
    if (not isinstance(solvers, list) or not solvers or any(not isinstance(x, str) for x in solvers)
            or len(set(solvers)) != len(solvers)):
        raise ValidationError('Missing solver plan')
    for name in solvers:
        filename(name)
    if len({Path(x).stem for x in solvers}) != len(solvers) or {Path(x).stem for x in solvers} != set(runs):
        raise ValidationError('Solver input plan differs from runs')
    if not set([judge_name, *solvers]) <= hashes.keys():
        raise ValidationError('Missing solver/judge input hashes')
    cases, rubrics, _ = import_inputs(inputs/'cases.jsonl', inputs/'rubrics.jsonl')
    case_map = {x['id']: x for x in cases}
    rubric_map = rubrics
    judge_config = load_judge_config(inputs/judge_name)
    snapshots = {}
    for name in solvers:
        run = root/Path(name).stem
        _, run_manifest, _, _ = load_business_evidence(run)
        solver = load_solver_config(inputs/name)
        if (run_manifest['cases_sha256'] != sha(inputs/'cases.jsonl')
                or run_manifest['rubrics_sha256'] != sha(inputs/'rubrics.jsonl')
                or set(run_manifest['case_ids']) != set(case_map)
                or run_manifest['solver_config_sha256'] != digest(solver)
                or run_manifest['judge_config_sha256'] != digest(judge_config)
                or run_manifest['solver_model'] != solver['model']
                or run_manifest.get('configuration_names') != [c['name'] for c in solver['configurations']]
                or run_manifest.get('repetitions') != solver.get('repetitions', 1)):
            raise ValidationError('Saved source configuration differs from run')
        if run_manifest.get('evidence_kind') == 'synthetic-fixture-not-model-results' and not synthetic:
            raise ValidationError('Fixture source requires fixture experiment label')
        responses = {(r['id'], r['model'], r['configuration'], r['repetition']): r
                     for r in load_jsonl(run/'responses.jsonl')}
        rows = load_jsonl(run/'records.jsonl')
        for row in rows:
            case = case_map[row['id']]; rubric = rubric_map[case['rubric_id']]
            if row['case_sha256'] != digest(case) or row['rubric_sha256'] != digest(rubric) or row['rubric_id'] != rubric['id']:
                raise ValidationError('Actual task/rubric differs from saved verdict')
            if row['judge']['status'] == 'evaluated':
                j = row['judge']; response = responses[(row['id'], row['model'], row['configuration'], row['repetition'])]
                raw = {'case_id': row['id'], 'criteria': j.get('criteria'), 'critical_errors': j.get('critical_errors')}
                parsed = parse_judgement(canonical(raw), case, rubric, response['response'])
                if parsed['score'] != row['score'] or parsed['passed'] is not row['passed']:
                    raise ValidationError('Saved aggregate differs from validated criteria')
        snapshots[run.name] = solver
    result = compare_runs(paths, p)
    result['evidence_kind'] = 'synthetic-fixture-not-model-results' if synthetic else 'saved-model-inference-claims'
    result['source_experiment_sha256'] = sha(manifest_path)
    recommendation = None
    if result['selected'] is not None:
        winner = result['selected']; solver = snapshots[winner['run']]
        matched = next(c for c in solver['configurations'] if c['name'] == winner['configuration'])
        # Export only the measured model/instruction/parameters. No API connection,
        # credentials, commands, guessed defaults or promise of future performance.
        recommendation = {'model': solver['model'], 'configuration': matched['name'],
            'instruction': matched.get('instruction', ''), 'parameters': matched.get('parameters', {}),
            'source_solver_config_sha256': digest(solver), 'status': 'proposed_for_human_review'}
    return result, recommendation
