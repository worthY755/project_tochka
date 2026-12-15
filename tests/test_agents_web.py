"""Веб-демо-оболочка: тесты без сети и внешних моделей (кроме локального HTTP и subprocess демо)."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from nir_eval.business.schema import ValidationError
from nir_eval.web.server import DemoApp, _valid_export, NAME_RE, ROOT, EXPORT_FILES

try:
    import langgraph.graph  # noqa: F401
    HAVE_LANGGRAPH = True
except ImportError:
    HAVE_LANGGRAPH = False


def make_export(base: Path) -> Path:
    export = base / 'demo-card' / 'export'
    export.mkdir(parents=True)
    for name in EXPORT_FILES:
        (export / name).write_text('{"schema_version":"process-analyst-v1"}\n', encoding='utf-8')
    return export


class HelperTests(unittest.TestCase):
    def test_export_validation_requires_all_five_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            export = make_export(Path(tmp))
            self.assertTrue(_valid_export(export))
            (export / 'confirmation.json').unlink()
            self.assertFalse(_valid_export(export))

    def test_run_name_is_sanitised(self):
        self.assertTrue(NAME_RE.match('demo_2026'))
        self.assertFalse(NAME_RE.match('../escape'))
        self.assertFalse(NAME_RE.match('имя-по-русски'))
        self.assertFalse(NAME_RE.match('a' * 65))


class AppTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name)
        self.export = make_export(self.base)
        self.runs = self.base / 'runs'
        self.runs.mkdir()
        self.app = DemoApp(self.runs, [self.base])

    def tearDown(self):
        self.tmp.cleanup()

    def test_cards_discovered_in_custom_dir(self):
        cards = self.app.cards()
        paths = [c['path'] for c in cards]
        self.assertIn(str(self.export), paths)

    def test_start_rejects_unknown_card(self):
        outcome = self.app.start(str(self.base / 'no-such-card'), 'name')
        self.assertIn('error', outcome)

    def test_start_rejects_existing_output(self):
        (self.runs / 'taken').mkdir()
        outcome = self.app.start(str(self.export), 'taken')
        self.assertIn('error', outcome)

    def test_artifact_rejects_traversal(self):
        (self.runs / 'r1').mkdir()
        served = self.app.artifact('r1', '../../secret.json')
        self.assertIsNone(served)

    def test_artifact_rejects_disallowed_extension(self):
        (self.runs / 'r1').mkdir()
        (self.runs / 'r1' / 'run.exe').write_bytes(b'MZ')
        self.assertIsNone(self.app.artifact('r1', 'run.exe'))

    def test_status_missing_run_is_none(self):
        self.assertIsNone(self.app.status('missing-run'))

    @unittest.skipUnless(HAVE_LANGGRAPH, 'agents extra not installed')
    def test_demo_run_end_to_end(self):
        import time
        card = ROOT / 'examples' / 'agents_demo' / 'export'
        if not _valid_export(card):
            self.skipTest('examples/agents_demo/export is not available')
        outcome = self.app.start(str(card), 'web_test_demo')
        self.assertEqual(outcome.get('ok'), True, outcome)
        deadline = time.monotonic() + 90
        info = None
        while time.monotonic() < deadline:
            info = self.app.status('web_test_demo')
            if info is not None and info['result'] is not None:
                break
            time.sleep(0.5)
        self.assertIsNotNone(info, 'run directory was not created; CLI refused the card')
        self.assertIsNotNone(info['result'], 'demo run did not finish in time')
        self.assertTrue(info['validation_only'])
        manifest = json.loads((self.runs / 'web_test_demo' / 'orchestration-manifest.json').read_text(encoding='utf-8'))
        self.assertEqual(manifest['state'], 'validation_only')
        detail = self.app.detail('web_test_demo')
        self.assertIsNotNone(detail['artifacts'])
        served = self.app.artifact('web_test_demo', 'matrix/solver-000/report.html')
        self.assertIsNotNone(served)


if __name__ == '__main__':
    unittest.main()
