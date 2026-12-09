"""Analyst workflow and real localhost transport; no paid or external model calls."""
from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
from pathlib import Path
import tempfile
from threading import Thread
import unittest
from unittest.mock import Mock, patch

from nir_eval.business.evaluation import build_solver_messages
from nir_eval.business.schema import ValidationError, canonical, import_inputs, strict_json
from nir_eval.providers import Generation, OpenAICompatibleProvider, ProviderError
from nir_eval.process_analyst import Analyst, AnalystError, CARD_VERSION, solver_case, validate_card
from nir_eval.process_analyst.__main__ import main
from nir_eval.process_analyst.agent import GROUNDING_INSTRUCTION


def proposal():
    """Synthetic test data, not a decision for a real company."""
    return {
        'process': {'name': 'Письма клиентам', 'goal': 'Ответить по предоставленным правилам'},
        'case': {'id': 'case-1', 'task': 'Ответьте клиенту по правилам. Не обещайте неизвестных сроков.',
                 'context': 'Клиент спрашивает о возврате.', 'rubric_id': 'rubric-1'},
        'rubric': {'id': 'rubric-1', 'criteria': [
            {'id': 'facts', 'description': 'Ответ соответствует предоставленным правилам.', 'weight': 1}],
            'critical_errors': [{'id': 'promise', 'description': 'Обещаны неизвестные сроки.'}],
            'pass_threshold': 0.8},
        'policy': {'min_mean_judge_score': 0.8, 'min_judge_coverage': 1,
                   'min_judge_pass_rate': 0.9, 'max_generation_error_rate': 0,
                   'max_judge_critical_error_rate': 0, 'min_tasks': 1, 'objective': 'quality',
                   'max_mean_solver_latency_seconds': 10,
                   'max_mean_total_latency_seconds': None, 'max_mean_cost_usd': None},
    }


def model_reply(card=True, **changes):
    data = {'message': 'Предлагаю проверить точность и отсутствие выдуманных обещаний.',
            'questions': [], 'card': proposal() if card is True else (card if isinstance(card, dict) else None)}
    if not card:
        data['questions'] = ['Что считать успешным результатом?']
    data.update(changes)
    return Generation(canonical(data), {'prompt_tokens': 100, 'completion_tokens': 50})


class AnalystTests(unittest.TestCase):
    def agent(self, *replies, **settings):
        provider = Mock()
        provider.generate.side_effect = replies or [model_reply()]
        return Analyst(provider, 'fixture-model', **settings)

    def test_questions_then_review_then_explicit_confirmation(self):
        agent = self.agent(model_reply(False), model_reply())
        first = agent.turn('Нужны ответы клиентам.')
        self.assertIsNone(first.review_id)
        self.assertTrue(first.questions)
        with tempfile.TemporaryDirectory() as root:
            with self.assertRaises(AnalystError):
                agent.export(Path(root) / 'not-confirmed')
            second = agent.turn('Согласованы требования и ограничения тестового примера.')
            self.assertIn('Минимальное среднее качество: 80.0%', second.review)
            self.assertIn('Критические ошибки:', second.review)
            self.assertIn('вес 1', second.review)
            with self.assertRaises(AnalystError):
                agent.export(Path(root) / 'still-not-confirmed')
            agent.confirm(second.review_id)
            output = agent.export(Path(root) / 'confirmed')
            cases, rubrics, _ = import_inputs(output / 'cases.jsonl', output / 'rubrics.jsonl')
            self.assertEqual(len(cases), 1)
            self.assertEqual(rubrics['rubric-1']['pass_threshold'], 0.8)
            card = strict_json((output / 'task_card.json').read_text())
            self.assertEqual(card['schema_version'], CARD_VERSION)
            self.assertEqual(card['policy']['max_mean_solver_latency_seconds'], 10)
            confirmation = strict_json((output / 'confirmation.json').read_text())
            self.assertEqual(confirmation['card_sha256'], second.review_id)
            self.assertIsNone(confirmation['calls'][0]['cost_usd'])

    def test_new_answer_and_failed_request_revoke_previous_confirmation(self):
        agent = self.agent(model_reply(), ProviderError('private-provider-error'))
        turn = agent.turn('Описание')
        agent.confirm(turn.review_id)
        with self.assertRaises(AnalystError):
            agent.turn('Измените требования.')
        with self.assertRaises(AnalystError):
            agent.confirm(turn.review_id)
        with tempfile.TemporaryDirectory() as root:
            with self.assertRaises(AnalystError):
                agent.export(Path(root) / 'stale')

    def test_changed_card_rejects_old_review_id(self):
        changed = proposal()
        changed['policy']['max_mean_solver_latency_seconds'] = 5
        agent = self.agent(model_reply(), model_reply(card=changed))
        old = agent.turn('Описание')
        new = agent.turn('Измените время на 5 секунд.')
        self.assertNotEqual(old.review_id, new.review_id)
        with self.assertRaises(AnalystError):
            agent.confirm(old.review_id)
        agent.confirm(new.review_id)

    def test_model_cannot_supply_approval_or_replace_documents(self):
        for field in ('confirmed', 'documents', 'schema_version'):
            card = proposal()
            card[field] = True
            agent = self.agent(model_reply(card=card))
            with self.subTest(field=field), self.assertRaises(AnalystError):
                agent.turn('Описание')

    def test_no_hidden_policy_rubric_defaults_or_mismatched_ids(self):
        changes = [
            lambda c: c['policy'].pop('min_judge_coverage'),
            lambda c: c['rubric'].pop('pass_threshold'),
            lambda c: c['rubric']['criteria'][0].pop('weight'),
            lambda c: c['rubric'].pop('critical_errors'),
            lambda c: c['case'].update(rubric_id='another'),
            lambda c: c['policy'].update(min_mean_judge_score=None),
            lambda c: c['policy'].update(max_mean_cost_usd=-1),
            lambda c: c['case'].update(reference=None),
            lambda c: c['case'].update(context={'fact': 'not a string'}),
            lambda c: c.update(policy=['min_mean_judge_score=0.8']),
        ]
        for change in changes:
            card = proposal()
            change(card)
            agent = self.agent(model_reply(card=card))
            with self.subTest(change=change), self.assertRaises(AnalystError):
                agent.turn('Описание')

    def test_documents_are_passed_once_and_excluded_from_evaluation_leak(self):
        document = {'name': 'rules.txt', 'text': 'UNIQUE-DOCUMENT: правила компании.'}
        agent = self.agent(model_reply(), model_reply(), documents=[document])
        first = agent.turn('Описание')
        agent.turn('Сохраните выбранные требования.')
        messages = agent.provider.generate.call_args.args[0]
        self.assertEqual(messages[1]['content'].count(document['text']), 1)
        card = agent.confirm(first.review_id)  # Identical full content has the same review hash.
        case = solver_case(card)
        solver = json.loads(build_solver_messages(case)[1]['content'])
        self.assertEqual(set(solver), {'task', 'context'})
        self.assertEqual(solver['context'].count(document['text']), 1)
        self.assertNotIn('pass_threshold', solver)
        self.assertNotIn('rubric', solver)

    def test_mutation_of_input_or_returned_card_cannot_change_approved_data(self):
        docs = [{'name': 'rules.txt', 'text': 'Исходные правила.'}]
        agent = self.agent(documents=docs)
        docs[0]['text'] = 'Подмена'
        turn = agent.turn('Описание')
        card = agent.confirm(turn.review_id)
        card['documents'][0]['text'] = 'Другая подмена'
        self.assertEqual(agent.confirm(turn.review_id)['documents'][0]['text'], 'Исходные правила.')

    def test_invalid_json_and_provider_errors_are_bounded_and_do_not_leak(self):
        secret = 'private-test-error'
        for reply in (Generation('not-json-' + secret), ProviderError(secret)):
            agent = self.agent(reply, model_reply(), max_calls=2)
            with self.subTest(reply=reply):
                with self.assertRaises(AnalystError) as raised:
                    agent.turn('Описание')
                self.assertNotIn(secret, str(raised.exception))
                self.assertEqual(agent.provider.generate.call_count, 1)
                self.assertEqual(len(agent.calls), 1)
                self.assertIsNone(agent.calls[0]['cost_usd'])
                self.assertIsNotNone(agent.retry().review_id)
                self.assertEqual(len(agent.calls), 2)
                with self.assertRaises(AnalystError):
                    agent.turn('Ещё один запрос')
                self.assertEqual(agent.provider.generate.call_count, 2)

    def test_duplicate_keys_nan_questions_with_ready_card_are_rejected(self):
        replies = [Generation('{"message":"one","message":"two","questions":[],"card":null}'),
                   Generation('{"message":"one","questions":[],"card":NaN}'),
                   model_reply(questions=['Нерешённый вопрос']),
                   model_reply(False, questions=[])]
        for reply in replies:
            agent = self.agent(reply)
            with self.subTest(reply=reply), self.assertRaises(AnalystError):
                agent.turn('Описание')

    def test_export_never_overwrites_existing_directory(self):
        agent = self.agent()
        turn = agent.turn('Описание')
        agent.confirm(turn.review_id)
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / 'other-work'
            path.mkdir()
            marker = path / 'keep.txt'
            marker.write_text('untouched')
            with self.assertRaises(FileExistsError):
                agent.export(path)
            self.assertEqual(marker.read_text(), 'untouched')
            self.assertEqual(list(path.iterdir()), [marker])

    def test_large_context_fails_before_network_call(self):
        agent = self.agent(max_input_bytes=50)
        with self.assertRaises(AnalystError):
            agent.turn('Очень длинное описание ' * 10)
        agent.provider.generate.assert_not_called()
        self.assertEqual(agent.calls, [])

    def test_api_output_modes_and_no_silent_fallback(self):
        for mode, expected in [('prompt', None), ('json', 'json_object'), ('schema', 'json_schema')]:
            agent = self.agent(output_mode=mode)
            agent.turn('Описание')
            parameters = agent.provider.generate.call_args.args[2]
            actual = parameters.get('response_format', {}).get('type')
            self.assertEqual(actual, expected)
        agent = self.agent(ProviderError('unsupported-format'), output_mode='schema')
        with self.assertRaises(AnalystError):
            agent.turn('Описание')
        self.assertEqual(agent.provider.generate.call_count, 1)

    def test_explicit_unknown_quality_is_not_replaced_by_zero_or_other_threshold(self):
        agent = self.agent()
        first = agent.turn('Минимальное среднее качество ещё не согласовано. Порог зачёта ответа 0.8.')
        self.assertIsNone(first.review_id)
        self.assertTrue(first.questions)
        agent.provider.generate.assert_not_called()
        second = agent.turn('Остальные требования прежние.')
        self.assertIsNone(second.review_id)
        agent.provider.generate.assert_not_called()
        third = agent.turn('80%')
        self.assertIsNotNone(third.review_id)
        self.assertEqual(agent.provider.generate.call_count, 1)

    def test_business_fact_unknown_does_not_make_known_policy_unknown(self):
        agent = self.agent()
        turn = agent.turn('Причина задержки неизвестна. Минимальное среднее качество 0.8.')
        self.assertIsNotNone(turn.review_id)

    def test_explicit_no_limit_resolves_only_nullable_requirement(self):
        agent = self.agent()
        self.assertIsNone(agent.turn('Средняя стоимость неизвестна.').review_id)
        self.assertIsNotNone(agent.turn('На среднюю стоимость ограничений нет.').review_id)

    def test_grounding_reaches_executor_and_human_review_even_if_model_omits_it(self):
        agent = self.agent()
        turn = agent.turn('Описание')
        self.assertIn(GROUNDING_INSTRUCTION, turn.review)
        card = agent.confirm(turn.review_id)
        messages = build_solver_messages(solver_case(card))
        self.assertIn(GROUNDING_INSTRUCTION, json.loads(messages[1]['content'])['task'])

    def test_grounding_is_not_duplicated_when_model_already_includes_it(self):
        card = proposal()
        card['case']['task'] += '\n\n' + GROUNDING_INSTRUCTION
        agent = self.agent(model_reply(card=card))
        turn = agent.turn('Описание')
        self.assertEqual(agent.confirm(turn.review_id)['case']['task'].count(GROUNDING_INSTRUCTION), 1)

    def test_latest_correction_is_last_message_after_old_draft(self):
        agent = self.agent(model_reply(), model_reply())
        agent.turn('Начальные требования')
        correction = 'Теперь время 5 секунд вместо 10.'
        agent.turn(correction)
        messages = agent.provider.generate.call_args.args[0]
        self.assertEqual(messages[-1], {'role': 'user', 'content': correction})
        context = strict_json(messages[1]['content'])
        self.assertEqual(context['draft']['policy']['max_mean_solver_latency_seconds'], 10)
        self.assertNotIn(correction, messages[1]['content'])

    def test_cli_prints_review_and_requires_confirmation_command(self):
        provider = Mock()
        provider.generate.return_value = model_reply()
        with tempfile.TemporaryDirectory() as root:
            output = Path(root) / 'card'
            with patch('nir_eval.process_analyst.__main__.OpenAICompatibleProvider', return_value=provider), \
                    patch('builtins.input', side_effect=['Описание', '/confirm']), \
                    patch('sys.stdout', new_callable=io.StringIO) as stdout:
                result = main(['--base-url', 'http://localhost/v1', '--model', 'test', '--output', str(output)])
            self.assertEqual(result, 0)
            self.assertIn('КАРТОЧКА ДЛЯ ПОДТВЕРЖДЕНИЯ', stdout.getvalue())
            self.assertTrue((output / 'confirmation.json').is_file())

    def test_cli_exit_does_not_export_unapproved_proposal(self):
        provider = Mock()
        provider.generate.return_value = model_reply()
        with tempfile.TemporaryDirectory() as root:
            output = Path(root) / 'card'
            with patch('nir_eval.process_analyst.__main__.OpenAICompatibleProvider', return_value=provider), \
                    patch('builtins.input', side_effect=['Описание', '/exit']), \
                    patch('sys.stdout', new_callable=io.StringIO):
                self.assertEqual(main(['--base-url', 'http://localhost/v1', '--model', 'test', '--output', str(output)]), 0)
            self.assertFalse(output.exists())


class LocalHTTPAnalystTests(unittest.TestCase):
    def test_actual_http_transport_and_compatible_export(self):
        captured = []

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                captured.append((self.path, json.loads(self.rfile.read(int(self.headers['Content-Length'])))))
                data = canonical({'choices': [{'message': {'content': model_reply().text}, 'finish_reason': 'stop'}],
                                  'usage': {'prompt_tokens': 100, 'completion_tokens': 50, 'cost': 0.002}}).encode()
                self.send_response(200)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Content-Length', str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args):
                pass

        server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            provider = OpenAICompatibleProvider({'type': 'openai-compatible',
                                                 'base_url': 'http://127.0.0.1:' + str(server.server_port) + '/v1'})
            agent = Analyst(provider, 'fixture-model')
            turn = agent.turn('Тестовый процесс и согласованные условия.')
            agent.confirm(turn.review_id)
            with tempfile.TemporaryDirectory() as root:
                output = agent.export(Path(root) / 'export')
                import_inputs(output / 'cases.jsonl', output / 'rubrics.jsonl')
            self.assertEqual(captured[0][0], '/v1/chat/completions')
            self.assertEqual(captured[0][1]['model'], 'fixture-model')
            self.assertNotIn('tools', captured[0][1])
            self.assertEqual(captured[0][1]['response_format'], {'type': 'json_object'})
            self.assertEqual(agent.calls[0]['cost_usd'], 0.002)
            self.assertEqual(agent.calls[0]['usage']['prompt_tokens'], 100)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)


if __name__ == '__main__':
    unittest.main()
