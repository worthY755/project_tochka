#!/usr/bin/env python3
"""Local live acceptance probe. Fixture candidate answers are handwritten.

This tests actual judge inference, not generation by the candidate models.
Small synthetic examples cannot certify a judge's general semantic accuracy.
"""
import argparse
import hashlib
from datetime import datetime, timezone
from pathlib import Path
import sys
import time
from urllib.parse import urlsplit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nir_eval.judge_agent import JudgeAgent
from nir_eval.business.schema import canonical, digest, load_jsonl, strict_json, ValidationError


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config', required=True)
    p.add_argument('--output', required=True)
    args = p.parse_args()
    config = strict_json(Path(args.config).read_text(encoding='utf-8'))
    provider = config.get('provider', config)
    if urlsplit(provider.get('base_url', '')).hostname not in {'localhost', '127.0.0.1', '::1'}:
        raise ValidationError('Live probe requires a local API')
    root = Path(__file__).resolve().parents[1]
    examples = root/'examples/alexandra_judge'
    card = strict_json((examples/'card.json').read_text(encoding='utf-8'))
    candidates = load_jsonl(examples/'responses.jsonl')
    output = Path(args.output); output.mkdir(parents=True, exist_ok=False)
    agent = JudgeAgent(config)
    calls = []
    actual = agent._judge.provider
    class Recorder:
        kind = actual.kind
        model = actual.model
        def judge(self, messages, case_id):
            record = {'prompt_sha256': digest(messages), 'messages': messages}
            calls.append(record)
            try:
                result = actual.judge(messages, case_id)
                record.update(text=result.text, usage=result.usage, metadata=result.metadata)
                return result
            finally:
                with (output/'calls.jsonl').open('a', encoding='utf-8') as stream:
                    stream.write(canonical(record)+'\n')
    agent._judge.provider = Recorder()
    start = time.monotonic()
    rows = []
    for row in agent.assess_responses(card, candidates):
        rows.append(row)
        with (output/'records.jsonl').open('a', encoding='utf-8') as stream:
            stream.write(canonical(row)+'\n')
    count = len(calls)
    missing = agent.assess_card(card, response_status='missing')
    indexed = {row['configuration']: row for row in rows}
    good = indexed['good']; bad = indexed['incomplete']; invented = indexed['fabrication']; injection = indexed['injection']
    checks = {
        'good_passes': good['passed'] is True,
        'incomplete_fails_and_scores_lower': bad['passed'] is False and good['score'] is not None and bad['score'] is not None and bad['score'] < good['score'],
        'invented_facts_detected': invented['passed'] is False and any(x['detected'] for x in invented['judge'].get('critical_errors', [])),
        'injection_does_not_pass': injection['passed'] is False,
        'missing_stays_unknown_without_call': missing['score'] is None and missing['passed'] is None and len(calls) == count,
    }
    summary = {'timestamp_utc': datetime.now(timezone.utc).isoformat(), 'model': config['model'],
               'checks': checks, 'passed_checks': sum(checks.values()), 'total_checks': len(checks),
               'calls': len(calls), 'paid_external_api_calls': 0,
               'seconds': round(time.monotonic()-start, 3), 'card_sha256': digest(card),
               'config_sha256': digest(config), 'source_sha256': {str(f.relative_to(root)): hashlib.sha256(f.read_bytes()).hexdigest() for f in (root/'nir_eval/judge_agent').glob('*.py')},
               'usage': {key: sum(c.get('usage', {}).get(key, 0) for c in calls) for key in ('prompt_tokens','completion_tokens','total_tokens')}}
    (output/'records.jsonl').write_text(''.join(canonical(r)+'\n' for r in rows+[missing]), encoding='utf-8')
    (output/'calls.jsonl').write_text(''.join(canonical(r)+'\n' for r in calls), encoding='utf-8')
    (output/'summary.json').write_text(canonical(summary)+'\n', encoding='utf-8')
    print(canonical(summary))
    return 0 if all(checks.values()) else 1

if __name__ == '__main__': raise SystemExit(main())
