"""Локальный веб-сервер демо-оболочки Tochka.

UI ничего не вычисляет сам: он запускает существующий CLI (python -m nir_eval.agents
--demo) и показывает его артефакты. Только 127.0.0.1, только стандартная библиотека,
все чтения файлов — с явным encoding='utf-8' (урок приёмки v1 на Windows).
"""
from __future__ import annotations
import json
import os
import re
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from ..business.schema import canonical, strict_json

ROOT = Path(__file__).resolve().parents[2]
STATIC = Path(__file__).resolve().parent / 'static'
EXPORT_FILES = ('task_card.json', 'cases.jsonl', 'rubrics.jsonl', 'policy.json', 'confirmation.json')
NAME_RE = re.compile(r'^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$')
ALLOWED_EXT = {'.json', '.jsonl', '.html', '.csv', '.txt', '.log', '.md'}

_state = {'active': None, 'lock': threading.Lock(), 'console': []}


def _valid_export(path: Path) -> bool:
    return path.is_dir() and all((path / f).is_file() for f in EXPORT_FILES)


def _read_json(path: Path):
    try:
        return strict_json(path.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None


def _read_jsonl(path: Path, limit=None):
    rows = []
    try:
        with path.open('r', encoding='utf-8') as stream:
            for line in stream:
                line = line.strip()
                if not line:
                    continue
                try:
                    rows.append(json.loads(line))
                except ValueError:
                    break  # оборванная последняя строка активного прогона
    except OSError:
        return []
    return rows[-limit:] if limit else rows


class DemoApp:
    def __init__(self, runs_dir, card_dirs):
        self.runs_dir = Path(runs_dir).resolve()
        self.card_dirs = [Path(d).resolve() for d in card_dirs]

    # ---------- данные ----------
    def cards(self):
        found, seen = [], set()
        bases = [ROOT / 'examples', *self.card_dirs]
        for base in bases:
            if not base.is_dir():
                continue
            for child in sorted(base.iterdir()):
                candidates = [child, *sorted(child.glob('*/'))] if child.is_dir() else []
                for cand in candidates:
                    if _valid_export(cand) and str(cand) not in seen:
                        seen.add(str(cand))
                        found.append({'name': cand.parent.name if cand.name == 'export' else cand.name, 'path': str(cand)})
        return found

    def runs(self):
        rows = []
        if not self.runs_dir.is_dir():
            return rows
        for child in sorted(self.runs_dir.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
            manifest_path = child / 'orchestration-manifest.json'
            if not child.is_dir() or not manifest_path.is_file():
                continue
            manifest = _read_json(manifest_path) or {}
            result = _read_json(child / 'result.json') or {}
            decisions = _read_jsonl(child / 'decisions.jsonl')
            rows.append({
                'name': child.name,
                'state': manifest.get('state', 'unknown'),
                'validation_only': bool(manifest.get('validation_only')),
                'selection_status': (result.get('selection') or {}).get('status'),
                'model_calls': result.get('model_calls'),
                'steps': len(decisions),
                'created_utc': decisions[0]['at_utc'] if decisions and 'at_utc' in decisions[0] else None,
            })
        return rows

    def status(self, name):
        if not NAME_RE.match(name):
            return None
        run_dir = self.runs_dir / name
        with _state['lock']:
            active = _state['active'] == name
        if not run_dir.is_dir():
            if active:  # процесс запущен, но CLI ещё не создал папку
                return {'name': name, 'active': True, 'state': 'starting', 'validation_only': None,
                        'execution_plan': None, 'decisions': [], 'console_tail': list(_state['console'][-25:]), 'result': None}
            return None
        manifest = _read_json(run_dir / 'orchestration-manifest.json') or {}
        result = _read_json(run_dir / 'result.json')
        return {
            'name': name,
            'active': active,
            'state': manifest.get('state', 'unknown'),
            'validation_only': bool(manifest.get('validation_only')),
            'execution_plan': manifest.get('execution_plan'),
            'decisions': _read_jsonl(run_dir / 'decisions.jsonl', limit=100),
            'console_tail': list(_state['console'][-25:]) if _state['active'] == name else [],
            'result': result,
        }

    def detail(self, name):
        info = self.status(name)
        if info is None:
            return None
        run_dir = self.runs_dir / name
        knowledge = _read_jsonl(run_dir / 'knowledge_entries.jsonl')
        return {
            **info,
            'comparison': _read_json(run_dir / 'comparison.json'),
            'agents_config': _read_json(run_dir / 'agents-config.json'),
            'knowledge_entries': knowledge[-3:],
            'artifacts': [
                {'label': 'result.json', 'file': 'result.json'},
                {'label': 'comparison.json', 'file': 'comparison.json'},
                {'label': 'decisions.jsonl', 'file': 'decisions.jsonl'},
                {'label': 'orchestration-manifest.json', 'file': 'orchestration-manifest.json'},
                {'label': 'знание (knowledge_entries)', 'file': 'knowledge_entries.jsonl'},
                {'label': 'отчёт движка (report.html)', 'file': 'matrix/solver-000/report.html'},
            ],
        }

    def artifact(self, name, rel):
        run_dir = (self.runs_dir / name).resolve()
        target = (run_dir / rel).resolve()
        if not NAME_RE.match(name) or not target.is_relative_to(run_dir) or target.suffix.lower() not in ALLOWED_EXT:
            return None
        if not target.is_file():
            return None
        ctype = {'.html': 'text/html; charset=utf-8', '.json': 'application/json; charset=utf-8',
                '.jsonl': 'text/plain; charset=utf-8', '.csv': 'text/csv; charset=utf-8'}.get(target.suffix.lower(), 'text/plain; charset=utf-8')
        return target.read_bytes(), ctype

    # ---------- запуск ----------
    def start(self, card, name):
        if not NAME_RE.match(name):
            return {'error': 'Имя прогона: латиница, цифры, дефис (до 64 символов)'}
        card_path = Path(card).resolve()
        if not any(card_path.is_relative_to(base) for base in [ROOT, *self.card_dirs]) or not _valid_export(card_path):
            return {'error': 'Карточка не найдена среди доступных экспортов'}
        out = self.runs_dir / name
        if out.exists():
            return {'error': 'Папка прогона уже существует: выберите новое имя'}
        with _state['lock']:
            if _state['active'] is not None:
                return {'error': 'Демо уже выполняется: ' + _state['active']}
            _state['active'] = name
            _state['console'] = []
        env = {**os.environ, 'PYTHONIOENCODING': 'utf-8', 'PYTHONUTF8': '1'}
        proc = subprocess.Popen(
            [sys.executable, '-m', 'nir_eval.agents', '--card', str(card_path), '--output', str(out), '--demo'],
            cwd=str(ROOT), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding='utf-8', errors='replace', env=env)

        def worker():
            try:
                for line in proc.stdout:
                    line = line.rstrip()
                    if line:
                        _state['console'].append(line)
                proc.wait()
            finally:
                with _state['lock']:
                    _state['active'] = None

        threading.Thread(target=worker, name='tochka-web-demo', daemon=True).start()
        return {'ok': True, 'name': name}


class Handler(BaseHTTPRequestHandler):
    app: DemoApp = None  # назначается в main()

    def log_message(self, fmt, *args):
        pass  # тише в консоли демо

    def _send(self, data, ctype='application/json; charset=utf-8', code=200):
        self.send_response(code)
        self.send_header('Content-Type', ctype)
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _json(self, obj, code=200):
        self._send(canonical(obj).encode('utf-8'), code=code)

    def do_GET(self):
        path = self.path.split('?')[0]
        if path == '/':
            data = (STATIC / 'index.html').read_bytes()
            return self._send(data, 'text/html; charset=utf-8')
        if path.startswith('/static/'):
            target = (STATIC / path[len('/static/'):]).resolve()
            if not target.is_relative_to(STATIC) or not target.is_file():
                return self._json({'error': 'not found'}, 404)
            ctype = 'text/css; charset=utf-8' if target.suffix == '.css' else (
                'application/javascript; charset=utf-8' if target.suffix == '.js' else 'text/plain; charset=utf-8')
            return self._send(target.read_bytes(), ctype)
        if path == '/api/cards':
            return self._json({'cards': self.app.cards()})
        if path == '/api/runs':
            return self._json({'runs': self.app.runs()})
        if path == '/api/run/status':
            name = self.query().get('name', [''])[0]
            info = self.app.status(name)
            return self._json(info if info is not None else {'error': 'run not found'}, 200 if info else 404)
        if path == '/api/run/detail':
            name = self.query().get('name', [''])[0]
            info = self.app.detail(name)
            return self._json(info if info is not None else {'error': 'run not found'}, 200 if info else 404)
        if path == '/api/artifact':
            q = self.query()
            served = self.app.artifact(q.get('name', [''])[0], q.get('file', [''])[0])
            if served is None:
                return self._json({'error': 'not allowed'}, 404)
            data, ctype = served
            return self._send(data, ctype)
        return self._json({'error': 'not found'}, 404)

    def do_POST(self):
        if self.path != '/api/run':
            return self._json({'error': 'not found'}, 404)
        try:
            length = int(self.headers.get('Content-Length') or 0)
            body = json.loads(self.rfile.read(length).decode('utf-8')) if length else {}
            if not isinstance(body, dict):
                raise ValueError('bad body')
        except (ValueError, OSError):
            return self._json({'error': 'Некорректный запрос'}, 400)
        outcome = self.app.start(str(body.get('card') or ''), str(body.get('output') or ''))
        if 'error' in outcome:
            return self._json(outcome, 400)
        return self._json(outcome)

    def query(self):
        from urllib.parse import parse_qs, urlparse
        return parse_qs(urlparse(self.path).query)


def main(port=8765, runs_dir=None, card_dirs=()):
    runs = Path(runs_dir).resolve() if runs_dir else ROOT / 'runs'
    Handler.app = DemoApp(runs, list(card_dirs))
    server = ThreadingHTTPServer(('127.0.0.1', port), Handler)
    print(f'Tochka веб-демо: http://127.0.0.1:{server.server_address[1]}  (прогоны: {runs}; Ctrl+C — выход)')
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0
