# Карта структуры репозитория

Что где лежит и зачем — для навигации по проекту. Дата: 16.12.2026. Пять агентов живут в **пяти отдельных пакетах** внутри `nir_eval/`; корневые файлы `nir_eval/` — это не «мусор от прототипа», а рабочее ядро (движок + CLI), на котором держатся все 617 автотестов.

## Пять агентов (пять пакетов)

| Пакет | Агент | Автор | Что внутри |
|---|---|---|---|
| `nir_eval/agents/orchestrator/` | **Оркестратор** | Топчий | `graph.py` (LangGraph-граф), `tools.py` (6 инструментов-привратников), `transport.py` (LLM-вызовы с tool calling), `mcp.py` + `mcp_schema.py` (внешние инструменты), `prompts.py`, `state.py`, `decisions.py` (журнал решений), `demo.py` (офлайн-валидация без моделей) |
| `nir_eval/agents/runner/` | **Прогонщик** | Топчий | `card_adapter.py` (проверка подтверждённой карточки), `prompt_builder.py` (базовый промпт + блоки техник), `node.py` (запуск матрицы движка, resume), `runrecord.py` (агрегаты для отбора) |
| `nir_eval/agents/rag/` | — инфраструктура прогонщика | Топчий (v2) | `chunks.py` (чанкинг), `embeddings.py` (канал /embeddings), `ranking.py` (BM25 + RRF), `citations.py`, `pipeline.py` |
| `nir_eval/process_analyst/` | **Опросник** (аналитик процессов) | Клинная | `agent.py` (диалог), `schema.py` (контракт TaskCard), `requirements.py` (защита от подстановки значений), `__main__.py` (CLI) |
| `nir_eval/judge_agent/` | **Судья** | Андрианова | `agent.py` (слепое оценивание), `calibration.py` (калибровка + допуск-гейт), `runs.py` (resume оценивания), `__main__.py` |
| `nir_eval/model_selector/` | **Выборщик** | Чакрыгин | `agent.py` + `evidence.py` (анализ и рекомендации), `knowledge.py` + `retrieval.py` + `embeddings.py` (база знаний, BM25+RRF), `knowledge_cli.py` |
| `nir_eval/agents/knowledge/` | — интерфейс выборщика | Топчий | контракт `KnowledgeBase.search/record` — «дверь», через которую оркестратор обращается к выборщику без изменения графа |
| `nir_eval/web/` | — веб-демо | Топчий | `server.py` (127.0.0.1, http.server) + `static/` — оболочка над CLI для демонстрации |

## Движок (детерминированное ядро прототипа — НЕ удалять)

| Файл/папка | Роль |
|---|---|
| `nir_eval/native_backend.py` | HTTP-транспорт Chat Completions + планировщик с ограниченной параллельностью, 429-cooldown |
| `nir_eval/business/` | `running.py` (матрицы solver+judge), `evaluation.py` (сборка промптов движка), `judging.py`, `selection.py`, `schema.py` (валидаторы контрактов) |
| `nir_eval/business_selection.py` | детерминированный отбор по политике |
| `nir_eval/resume.py` | продолжение прогона с переиспользованием и честными unknown |
| `nir_eval/experiment.py` | сравнение сохранённых прогонов |
| `nir_eval/app.py, cli.py, wizard.py, interactive.py, console_actions.py` | CLI прототипа: мастер `/эксперимент → /настройки → /прогон → /результаты` |
| `nir_eval/doctor*.py, diagnostics.py` | самодиагностика (прообраз `recover`) |
| `nir_eval/keys_cli.py, credentials.py, key_store.py` | локальное хранилище API-ключей |
| `nir_eval/providers.py, api_support.py, local_model.py, model_catalog.py` | подключение моделей, каталог, локальные серверы |
| `nir_eval/reporting.py, business_report.py` | HTML/CSV-отчёты |
| `nir_eval/spreadsheet.py, comparing.py, scoring.py, selection.py, datasets.py, importing.py, provenance.py, prompts.py, opencode.py, update_cli.py, setup_cli.py` | служебные модули CLI прототипа (исторический табличный модуль, импорт, хеши provenance и т.п.) — часть рабочего ядра, покрывается автотестами |

## Остальное

| Папка | Что |
|---|---|
| `docs/` | документация: `agents/` (карточки пяти агентов), METRICS, LIMITATIONS, спецификации v1/v2, отчёты участников |
| `tests/` | 617 автотестов; префиксы: `test_agents_*` (оркестратор/прогонщик/веб), `test_dmitry_*` (выборщик), `test_alexandra_judge*` + `test_judge_calibration_resume` (судья), `test_process_analyst` (опросник), остальные — движок |
| `examples/` | демо-экспорт карточки, конфиги `agents.json`, примеры калибровки и выборщика |
| `runs/, evidence/` | артефакты прогонов (append-only, не перезаписываются) |

## Запланированный рефакторинг (после защиты)

Перенос корневых модулей CLI в `nir_eval/cli/` и переименование устаревших имён — отдельной итерацией с полным прогоном тестов. До защиты структура заморожена: любые перемещения ломают импорты.
