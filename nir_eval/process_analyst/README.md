# Аналитик процессов Анастасии

Python-пакет `nir_eval.process_analyst`: диалоговый анализ требований,
предложения критериев качества и критических ошибок, формирование
и человеческое подтверждение TaskCard.

- [Навигация по всей части Анастасии](../../Anastasia_process_analyst/)
- [Отчёт о проделанной работе](../../docs/ANASTASIA_WORK_REPORT_RU.md)
- [Инструкция запуска и Python API](../../docs/PROCESS_ANALYST_RU.md)
- [Принятые решения](../../docs/PROCESS_ANALYST_DECISIONS_RU.md)
- [Результаты испытаний](../../docs/PROCESS_ANALYST_LIVE_TEST_RU.md)
- [Автоматические тесты](../../tests/test_process_analyst.py)

Из корня проекта:

```bash
python3 -m nir_eval.process_analyst --help
```

Файлы пакета: `agent.py` — диалог и экспорт; `schema.py` — контракт;
`requirements.py` — явная неопределённость требований;
`__main__.py` — CLI; `__init__.py` — программный интерфейс.
