# mini-agent — агент с инструментами, hybrid Qdrant и трассами

## Что демонстрирует
- Agentic loop (ReAct): LLM сама выбирает инструменты и порядок действий
- Function calling / tool use
- Allowlist инструментов, лимит итераций, sandbox для файлов
- Инструмент `search_docs`: hybrid dense+sparse поиск в Qdrant с tenant_id
- Трассировка шагов с latency, `last_trace.json`
- pandas/NumPy анализ трасс (`agent.analyze_traces`)

## Инструменты
| Инструмент | Что делает | Безопасность |
|---|---|---|
| `calculator` | Арифметика | AST, без `eval` |
| `current_time` | UTC ISO | — |
| `read_file` | Чтение файла | sandbox, проверка path escape |
| `search_docs` | Hybrid-поиск по Qdrant | tenant_id + source фильтр |

## Запуск

Рабочая директория — папка `mini-agent`.

1. Qdrant и документы из проекта `ask-my-docs` (коллекция `docs`, tenant `default`).
   Локально Qdrant обычно доступен на `http://localhost:6333`.

2. Скопируйте переменные окружения и вставьте ключ Groq (или другого OpenAI-совместимого API):

```bash
copy .env.example .env
```

3. Установите зависимости (Python 3.11+):

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

4. Запустите агента:

```bash
python -m agent.main "сколько будет 12 * 8 + 5?"
python -m agent.main "прочитай sample.txt"
python -m agent.main "что написано в документации про запуск backend?"
```

Без аргументов агент спросит вопрос интерактивно:

```bash
python -m agent.main
```

После каждого запуска в корне появится `last_trace.json`.

## Анализ трасс

```bash
python -m agent.analyze_traces
python -m agent.analyze_traces last_trace.json
```

## Тесты

```bash
pytest -v
```

Тесты не требуют живого Qdrant и LLM: клиент и модели мокаются.

## Переменные окружения

| Переменная | Назначение | По умолчанию |
|---|---|---|
| `LLM_BASE_URL` | OpenAI-совместимый endpoint | Groq |
| `LLM_API_KEY` | Ключ API | пусто |
| `LLM_MODEL` | Имя модели | `llama-3.1-8b-instant` |
| `QDRANT_URL` | Адрес Qdrant | `http://localhost:6333` |
| `QDRANT_API_KEY` | Ключ Qdrant (если нужен) | пусто |
| `QDRANT_COLLECTION` | Коллекция | `docs` |
| `EMBEDDING_MODEL` | Dense-эмбеддинги | `all-MiniLM-L6-v2` |
| `SPARSE_MODEL` | Sparse (BM25) | `Qdrant/bm25` |
| `DEFAULT_TENANT` | Tenant в payload | `default` |
