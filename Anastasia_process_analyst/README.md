# Аналитик процессов — часть Анастасии

Агент уточняет бизнес-задачу, цель процесса, требования к качеству и ограничения,
предлагает критерии качества и критические ошибки. Результат — карточка задачи
`TaskCard`, которую человек проверяет и подтверждает перед передачей дальше.

Эта страница — точка входа во всю часть Анастасии. Исполняемый код находится
в рабочем Python-пакете проекта; переносить его из `nir_eval` не требуется.

## С чего начать

1. [Отчёт о проделанной работе](../docs/ANASTASIA_WORK_REPORT_RU.md) — что реализовано и проверено.
2. [Инструкция запуска и формат карточки](../docs/PROCESS_ANALYST_RU.md) — как запустить и подключить модель.
3. [Исходный код](../nir_eval/process_analyst/) — реализация агента.

## Где найти нужные файлы

| Что нужно | Ссылка |
| --- | --- |
| Диалог, подтверждение и экспорт | [agent.py](../nir_eval/process_analyst/agent.py) |
| Контракт TaskCard, валидация и адаптеры | [schema.py](../nir_eval/process_analyst/schema.py) |
| Обработка явно неизвестных числовых требований | [requirements.py](../nir_eval/process_analyst/requirements.py) |
| Команда запуска | [__main__.py](../nir_eval/process_analyst/__main__.py) |
| Программный интерфейс пакета | [__init__.py](../nir_eval/process_analyst/__init__.py) |
| Автоматические тесты | [test_process_analyst.py](../tests/test_process_analyst.py) |
| Скрипт живой проверки | [evaluate_process_analyst.py](../scripts/evaluate_process_analyst.py) |
| Принятые решения | [PROCESS_ANALYST_DECISIONS_RU.md](../docs/PROCESS_ANALYST_DECISIONS_RU.md) |
| Подробный результат живого теста | [PROCESS_ANALYST_LIVE_TEST_RU.md](../docs/PROCESS_ANALYST_LIVE_TEST_RU.md) |
| Итоговые показатели прогона | [summary.json](../evidence/process_analyst_local_2026-12-09/final/summary.json) |
| Входы и ответы модели | [records.jsonl](../evidence/process_analyst_local_2026-12-09/final/records.jsonl) |
| Журнал программных проверок | [unit-checks.log](../evidence/process_analyst_local_2026-12-09/unit-checks.log) |
| Подтверждение удаления временной модели | [cleanup.json](../evidence/process_analyst_local_2026-12-09/cleanup.json) |

## Запуск

Из корня репозитория, Python 3.10+:

```bash
python3 -m nir_eval.process_analyst --help
python3 -m unittest discover -s tests -p test_process_analyst.py -v
```

Для самого анализа нужно подключение к фактически доступной модели через
OpenAI-compatible API. Адрес, ID модели, режим вывода и способ передачи
документов описаны в [инструкции](../docs/PROCESS_ANALYST_RU.md).
Модуль сам не скачивает модель и не выбирает платный сервис.

## Что передаётся следующим компонентам

После подтверждения экспортируются `task_card.json`, `cases.jsonl`,
`rubrics.jsonl`, `policy.json` и `confirmation.json`. Аналитик работает перед
исполнителем и судьёй. Критерии и пороги утверждает человек.

## Проверка 9 декабря 2026 года

- **426 тестов проекта прошли**, включая **21 тест аналитика**.
- **883 проверки эталонных данных FinQA прошли**.
- Живой локальный прогон Qwen2.5 7B: **5 из 5 сценариев**, **4 вызова модели**.
- Платные внешние API не использовались; временная модель и runtime удалены.

Живой тест проведён на синтетических примерах письма поставщику. Он не
доказывает качество на любых бизнес-процессах. Критерии, критические ошибки
и готовое задание требуют человеческой проверки. Подробности и предыдущие
попытки сохранены в [материалах испытаний](../evidence/process_analyst_local_2026-12-09/).
