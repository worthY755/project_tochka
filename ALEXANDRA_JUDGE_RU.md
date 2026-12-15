# Агент-судья Александры — версия с калибровкой и resume

Роль: проверить ответы по утверждённым критериям, объяснить баллы 0–4 и отметить
критические ошибки. Код валидирует решение и вычисляет нормированную сводку.
Требования, веса и пороги берутся из подтверждённой карточки аналитика.

**Принятой модели пока нет.** Историческая Qwen2.5 7B прошла только 3/5
ожиданий. Новая версия блокирует обычную модельную оценку до принятой
калибровки. Диагностический режим выделен отдельно. Это исправление механизма
проверки, а не выдача модели неподтверждённого допуска.

## Навигация

- [Калибровка, допуск, продолжение прерванного запуска](ALEXANDRA_CALIBRATION_RESUME_RU.md).
- [Принятые решения](ALEXANDRA_JUDGE_DECISIONS_RU.md).
- [Отчёт о проделанной работе](ALEXANDRA_WORK_REPORT_RU.md).
- [Историческая проверка v1](ALEXANDRA_JUDGE_VALIDATION_RU.md).

## Быстрый старт

Python >=3.10; дополнительных зависимостей нет. Из корня project_tochka:

```bash
python3 -m nir_eval.judge_agent --help
python3 -m nir_eval.judge_agent prepare-labels --card examples/alexandra_judge/card.json --responses examples/alexandra_judge/responses.jsonl --output annotation-work
python3 -m unittest discover -s tests -p test_judge_calibration_resume.py -v
```

В annotation-work будут шаблоны с пустыми оценками и порогами. Их заполняют
проверяющий и владелец процесса. Нельзя считать их готовой разметкой.

Контроль без судьи (оценки неизвестны, интеллектуальная проверка не выполняется):

```bash
python3 -m nir_eval.judge_agent evaluate --card examples/alexandra_judge/card.json --responses examples/alexandra_judge/responses.jsonl --output runs/alexandra_no_judge
```

Для живой диагностики на самостоятельно запущенной локальной модели:

```bash
python3 -m nir_eval.judge_agent evaluate --card examples/alexandra_judge/card.json --responses examples/alexandra_judge/responses.jsonl --judge-config examples/alexandra_judge/judge.local.example.json --uncalibrated --output runs/alexandra_diagnostic
```

Такой запуск НЕ даёт допуска. Полный порядок приёмки — в инструкции выше.
Адрес и model ID в примере указывают на временный локальный сервер
127.0.0.1:11439, qwen2.5:7b; сам модуль не скачивает и не запускает веса.

## Контракты

Вход: карточка process-analyst-v1 и ответы исполнителя JSONL с id/model/
configuration/response, при необходимости status/repetition/provenance.
Карточка заранее подтверждается человеком. Подтверждение нельзя вывести
из одного наличия корректного JSON. Документы включаются в контекст один раз.
Модуль аналитика для импорта судьи не требуется.

Результат — records.jsonl, events.jsonl, manifest.json и снимки входов.
У каждого критерия — score, rationale и буквальные evidence; у критической
ошибки — detected, rationale и evidence. Неизвестные/ошибочные решения имеют
score=null, passed=null. Пропуски не заменяются нулевым качеством.

Имя модели-исполнителя скрыто от судьи. Инструкции в ответе — недоверенные
данные. Проверка структуры и цитат не гарантирует защиту от любой атаки
или правильность смысловой оценки — для этого нужна независимая калибровка.
RAG, инструменты модели и новые Python-зависимости отсутствуют.

Низкоуровневый JudgeAgent сохранён для совместимости и диагностики, но его
результат помечен diagnostic_not_admitted. Производственный вызов Python:
`evaluate_run(..., admission_run=...)`. Подробности допуска и resume —
[ALEXANDRA_CALIBRATION_RESUME_RU.md](ALEXANDRA_CALIBRATION_RESUME_RU.md).
