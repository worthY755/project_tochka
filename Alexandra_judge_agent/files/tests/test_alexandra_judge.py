import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from nir_eval.judge_agent import JudgeAgent, task_card_inputs
from nir_eval.judge_agent.__main__ import main
from nir_eval.business.providers import JudgeReply, JudgeUnavailable, BudgetedJudge
from nir_eval.business.schema import ValidationError

CASE = {'id': 'order1', 'task': 'Ask for delivery date.', 'context': 'Order A-104 is late.', 'rubric_id': 'email'}
RUBRIC = {'id': 'email', 'criteria': [{'id': 'request', 'description': 'Request new date', 'weight': 1}],
          'critical_errors': [{'id': 'invented', 'description': 'Invented facts'}], 'pass_threshold': .75}
POLICY = {'min_mean_judge_score': .8, 'min_judge_coverage': 1, 'min_judge_pass_rate': None,
          'max_generation_error_rate': 0, 'max_judge_critical_error_rate': 0, 'min_tasks': 1,
          'objective': 'quality', 'max_mean_solver_latency_seconds': None,
          'max_mean_total_latency_seconds': None, 'max_mean_cost_usd': None}
CARD = {'schema_version': 'process-analyst-v1', 'process': {'name': 'Letters', 'goal': 'New date'},
        'case': CASE, 'rubric': RUBRIC, 'policy': POLICY, 'documents': [{'name': 'order', 'text': '40 chairs'}]}
RESPONSE = {'id': 'order1', 'model': 'hidden-candidate', 'configuration': 'base', 'response': 'Please send new date.'}


def reply(score=4, critical=False):
    return json.dumps({'case_id': 'order1', 'criteria': [{'id': 'request', 'score': score,
        'rationale': 'Date requested.', 'evidence': [{'source': 'candidate', 'quote': 'new date'}]}],
        'critical_errors': [{'id': 'invented', 'detected': critical, 'rationale': 'Checked facts.',
        'evidence': [{'source': 'candidate', 'quote': 'new date'}] if critical else []}]})


class FakeJudge:
    kind = 'model-inference'
    model = 'fixture-only'
    def __init__(self, replies): self.replies = iter(replies); self.calls = []
    def judge(self, messages, case_id):
        self.calls.append(messages)
        value = next(self.replies)
        if isinstance(value, Exception): raise value
        return JudgeReply(value)


class JudgeTests(unittest.TestCase):
    def agent(self, replies, budget=10, repairs=0):
        fake = FakeJudge(replies)
        agent = JudgeAgent()
        agent._judge = BudgetedJudge(fake, budget, repairs)
        return agent, fake

    def test_guidance_preserves_budget_and_records_effective_prompt(self):
        fake = FakeJudge([reply()])
        with patch('nir_eval.judge_agent.agent.make_judge', return_value=BudgetedJudge(fake, 1, 0)):
            agent = JudgeAgent()
        row = agent.assess_card(CARD, RESPONSE['response'])
        from nir_eval.business.schema import digest
        self.assertIn('по-русски', fake.calls[0][0]['content'])
        self.assertEqual(row['judge']['provider_metadata']['effective_prompt_sha256'], digest(fake.calls[0]))
        self.assertIsNone(agent.assess_card(CARD, RESPONSE['response'])['score'])
        self.assertEqual(len(fake.calls), 1)

    def test_card_does_not_mutate_and_includes_documents_once(self):
        original = copy.deepcopy(CARD)
        case, _ = task_card_inputs(CARD)
        self.assertEqual(CARD, original)
        self.assertEqual(case['context'].count('40 chairs'), 1)

    def test_card_requires_explicit_threshold(self):
        card = copy.deepcopy(CARD); del card['rubric']['pass_threshold']
        with self.assertRaises(ValidationError): task_card_inputs(card)

    def test_card_unknown_version(self):
        card = copy.deepcopy(CARD); card['schema_version'] = 'future'
        with self.assertRaises(ValidationError): task_card_inputs(card)

    def test_duplicate_documents(self):
        card = copy.deepcopy(CARD); card['documents'] *= 2
        with self.assertRaises(ValidationError): task_card_inputs(card)

    def test_pass_and_candidate_identity_hidden(self):
        agent, fake = self.agent([reply()])
        row = list(agent.assess_responses(CARD, [RESPONSE]))[0]
        self.assertEqual(row['score'], 1); self.assertTrue(row['passed'])
        self.assertNotIn('hidden-candidate', json.dumps(fake.calls))
        self.assertEqual(row['model'], RESPONSE['model'])

    def test_critical_error_overrides_high_score(self):
        agent, _ = self.agent([reply(critical=True)])
        row = agent.assess_card(CARD, RESPONSE['response'])
        self.assertEqual(row['score'], 1); self.assertFalse(row['passed'])

    def test_low_score_fails(self):
        agent, _ = self.agent([reply(score=1)])
        self.assertFalse(agent.assess_card(CARD, RESPONSE['response'])['passed'])

    def test_no_model_is_unknown(self):
        row = JudgeAgent().assess_card(CARD, RESPONSE['response'])
        self.assertIsNone(row['score']); self.assertIsNone(row['passed'])

    def test_invalid_evidence_is_unknown(self):
        agent, _ = self.agent([reply().replace('new date', 'nonexistent quote')])
        row = agent.assess_card(CARD, RESPONSE['response'])
        self.assertEqual(row['status'], 'evaluation_error'); self.assertIsNone(row['score'])

    def test_network_failure_is_not_failed_quality(self):
        agent, fake = self.agent([JudgeUnavailable('judge_connection_unavailable')])
        row = agent.assess_card(CARD, RESPONSE['response'])
        self.assertIsNone(row['score']); self.assertEqual(len(fake.calls), 1)

    def test_missing_and_error_do_not_call_model(self):
        agent, fake = self.agent([])
        for status in ['missing', 'error']:
            self.assertIsNone(agent.assess_card(CARD, response_status=status)['score'])
        self.assertFalse(fake.calls)

    def test_shared_budget_includes_repair(self):
        agent, fake = self.agent(['invalid', reply()], budget=2, repairs=1)
        self.assertTrue(agent.assess_card(CARD, RESPONSE['response'])['passed'])
        self.assertIsNone(agent.assess_card(CARD, RESPONSE['response'])['score'])
        self.assertEqual(len(fake.calls), 2)

    def test_entire_batch_validated_before_calls(self):
        agent, fake = self.agent([])
        invalid = dict(RESPONSE, id='other')
        with self.assertRaises(ValidationError): agent.assess_responses(CARD, [RESPONSE, invalid])
        self.assertFalse(fake.calls)

    def test_duplicate_response_rejected(self):
        with self.assertRaises(ValidationError): JudgeAgent().assess_responses(CARD, [RESPONSE, RESPONSE])

    def test_mismatched_rubric_rejected(self):
        with self.assertRaises(ValidationError): JudgeAgent().assess(dict(CASE, rubric_id='other'), RUBRIC)

    def test_external_api_requires_explicit_permission(self):
        with self.assertRaises(ValidationError):
            JudgeAgent({'type': 'openai-compatible', 'base_url': 'https://example.com/v1', 'model': 'judge'})

    def test_cli_writes_records_and_refuses_overwrite(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root/'card.json').write_text(json.dumps(CARD))
            (root/'responses.jsonl').write_text(json.dumps(RESPONSE)+'\n')
            args = ['--card', str(root/'card.json'), '--responses', str(root/'responses.jsonl'), '--output', str(root/'out')]
            self.assertEqual(main(args), 0)
            self.assertEqual(json.loads((root/'out/manifest.json').read_text())['state'], 'complete')
            original = (root/'out/records.jsonl').read_bytes()
            self.assertEqual(main(args), 2)
            self.assertEqual(original, (root/'out/records.jsonl').read_bytes())

if __name__ == '__main__': unittest.main()
