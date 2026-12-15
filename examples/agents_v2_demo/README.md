# Демо второй итерации без моделей

Из корня репозитория после `python -m pip install -e '.[agents]'`:

```bash
python examples/agents_v2_demo/run_demo.py --output runs/agents_v2_demo
```

Папка должна быть новой. Работает на синтетической подтверждённой карточке;
оркестратор здесь явно scripted fixture, судья отключён, модельных вызовов нет.
Запускается только принадлежащий проекту stdio-калькулятор из `tests/`.
Внешних сетевых запросов, скачивания моделей и платных вызовов нет.

В `demo-summary.json`: длинный документ с `rag_used=true`, короткий с `false`,
`lexical_only`, `rag.calls=0`, `few_shot_source=retrieved`, `mcp_calls=1`.
Порог и окна уменьшены только для компактной фикстуры. Это оценка токенов,
а не токенизатор модели. То же явно записано в `token_count_basis`.

В `orchestration/matrix/retrieval/prepared.json` — чанки, точные символьные
интервалы, хеши, рейтинги и выбранный контекст с `[источник #id]`.
В `orchestration/decisions.jsonl` — MCP discovery и результат `add(2, 3)`.
В `orchestration/result.json` — закрытый процесс MCP и честный статус
`validation_only`; оценки/победитель не выдумываются. Диагностика цитат для
неисполненных solver-вызовов имеет статус `not_evaluated`.

Для боевого конфига см. [README агентов](../../nir_eval/agents/README.md).
Гибридный канал `/embeddings` проверяется локальным HTTP fixture в
`tests/test_agents_rag_v2.py`, а не этим демо.
