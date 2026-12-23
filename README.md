# mini-agent

CLI-агент с инструментами (tool calling), гибридным поиском по Qdrant,
локальным запуском через Ollama и памятью диалога.

## Что демонстрирует

- Agentic loop (ReAct): LLM сама выбирает инструменты и порядок действий
- Function calling / tool use
- Allowlist инструментов, лимит итераций, sandbox для файлов
- `search_docs`: hybrid dense + sparse поиск в Qdrant (RRF fusion)
- Изолированный Qdrant: свои порты, коллекция и volume
- Трассировка шагов: `thought`, `tool`, `args`, `result`, `latency_ms`, `tool_latency_ms`
- Память диалога: SQLite (`mini_agent.db`) + Qdrant `chat_history`
- Rolling summary: `--summarize` сжимает старые сообщения в summary через LLM
- Retrieval over history: `--retrieval` добавляет top-3 семантически близких реплик
- pandas / NumPy для анализа трасс (`agent.analyze_traces`)

## Инструменты

| Инструмент | Что делает | Безопасность |
|---|---|---|
| `calculator` | Арифметика (`+ - * / **`, унарный минус) | AST-обход, без `eval` |
| `current_time` | Текущее UTC-время в ISO 8601 | — |
| `read_file` | Чтение UTF-8 файла из `sandbox/` | `resolve()` + проверка `startswith(SANDBOX)`, лимит 200 КБ |
| `search_docs` | Hybrid-поиск по Qdrant | `tenant_id` + optional `source`, `top_k >= 3` |

## Архитектура

```
вопрос
  → run_agent(question, history)
       → messages = [system] + history + [user]
       → LLM (Ollama, OpenAI-compatible API)
            ├─ tool_calls → выполнение инструмента → role: tool
            │                → снова LLM → ... → final_answer
            └─ нет tool_calls → final_answer
       → Trace (steps, latency, iterations, stopped_reason)
       → last_trace.json

память:
  SQLite mini_agent.db      sessions / messages / summary
  Qdrant chat_history       session_id, role, text, created_at (dense)
  retrieval over history    search_history(session_id, query, top_k=3)
```

Qdrant изолирован от других проектов:

| Параметр | Значение |
|---|---|
| REST | `http://localhost:6335` |
| gRPC | `http://localhost:6336` |
| Коллекция | `mini_agent_docs` |
| Volume | `mini_agent_qdrant` |

## Быстрый старт

### 1. Qdrant

```bash
docker compose up -d
```

Проверка:

```bash
curl.exe http://localhost:6335/collections
```

### 2. Ollama

```bash
ollama list
```

Нужна модель с tool calling, например `qwen2.5:7b` или `llama3.1-tools:latest`.

### 3. Окружение

```bash
cp .env.example .env
pip install -r requirements.txt
```

Пример `.env`:

```env
LLM_BASE_URL=http://localhost:11434/v1
LLM_API_KEY=ollama
LLM_MODEL=qwen2.5:7b

QDRANT_URL=http://localhost:6335
QDRANT_API_KEY=
QDRANT_PREFER_GRPC=false
QDRANT_COLLECTION=mini_agent_docs
DEFAULT_TENANT=default

EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
EMBEDDING_DIM=384
SPARSE_MODEL=Qdrant/bm25
```

### 4. Ингест

```bash
python -m agent.ingest data
```

Ожидаемый вывод:

```
ingested data\faq.md: 3 chunks
ingested data\guide.md: 5 chunks
total chunks: 8
```

Проверка:

```bash
curl.exe http://localhost:6335/collections/mini_agent_docs
```

### 5. Запуск агента

```bash
python -m agent.main "Сколько будет (10 - 4) / 2?"
python -m agent.main "Прочитай sample.txt"
python -m agent.main "Какой порт использует Qdrant REST?"
```

С сессией (память между запусками):

```bash
python -m agent.main --session demo "Какой порт у Qdrant REST?"
python -m agent.main --session demo "А gRPC?"
```

С rolling summary и retrieval over history:

```bash
python -m agent.main --session demo --summarize --retrieval "Какой порт у Qdrant gRPC?"
```

Без аргументов — интерактивный ввод:

```bash
python -m agent.main
```

## Память диалога

| Слой | Где | Что хранит |
|---|---|---|
| Краткосрочная | SQLite `mini_agent.db` | последние `window=8` сообщений сессии |
| Rolling summary | SQLite `sessions.summary` | сжатое содержание старых сообщений (LLM) |
| Семантическая | Qdrant `chat_history` | `session_id`, `role`, `text`, `created_at` + dense-вектор |
| Retrieval over history | Qdrant `chat_history` | top-3 релевантных реплик по `session_id` |

Флаги:

- `--session <id>` — выбор сессии (по умолчанию `cli`).
- `--summarize` — при `len(messages) > 16` старые сообщения сжимаются в `summary`.
- `--retrieval` — при вопросе ищет top-3 в `chat_history` и добавляет их в контекст.

## Трассировка и анализ

После запуска сохраняется `last_trace.json`:

```json
{
  "question": "...",
  "steps": [
    {
      "thought": null,
      "tool": "search_docs",
      "args": {"query_text": "...", "top_k": 3},
      "result": "[1] data/faq.md ...",
      "latency_ms": 31567,
      "tool_latency_ms": 1500
    }
  ],
  "answer": "...",
  "total_ms": 54727,
  "iterations": 2,
  "stopped_reason": "final_answer"
}
```

Анализ:

```bash
python -m agent.analyze_traces
python -m agent.analyze_traces last_trace.json
```

Показывает `count / mean / median / max` по инструментам и шагам.

## Тесты

```bash
pytest -v
```

Тесты не требуют живого Qdrant и LLM: клиент и модели мокаются. Проверяются `calculator`, `read_file`, `search_docs` (ошибка при недоступном Qdrant, формат результата).

## Переменные окружения

| Переменная | Назначение | По умолчанию |
|---|---|---|
| `LLM_BASE_URL` | OpenAI-совместимый endpoint | `http://localhost:11434/v1` |
| `LLM_API_KEY` | Ключ API | `ollama` |
| `LLM_MODEL` | Имя модели | `qwen2.5:7b` |
| `QDRANT_URL` | Адрес Qdrant | `http://localhost:6335` |
| `QDRANT_API_KEY` | Ключ Qdrant | пусто |
| `QDRANT_PREFER_GRPC` | Использовать gRPC | `false` |
| `QDRANT_COLLECTION` | Коллекция | `mini_agent_docs` |
| `DEFAULT_TENANT` | Tenant в payload | `default` |
| `EMBEDDING_MODEL` | Dense-эмбеддинги | `all-MiniLM-L6-v2` |
| `EMBEDDING_DIM` | Размерность dense | `384` |
| `SPARSE_MODEL` | Sparse (BM25) | `Qdrant/bm25` |

## Ограничения

- Ollama на CPU: 7B — ~30–60 с на вопрос; `ollama ps` показывает `100% CPU`.
- `temperature=0.2` даёт вариативность ответов; для воспроизводимого eval нужен `temperature=0`.
- Summary и retrieval over history — дополнительные LLM/Qdrant-вызовы; включаются флагами.
- `search_docs` возвращает `ERROR:` строкой как observation, а не исключение — агент может отреагировать.
- Один `Step` на итерацию: если модель вернёт несколько `tool_calls` в одном сообщении, `Step` запишет последний.
- В проде: GPU/API вместо CPU Ollama, PostgreSQL вместо SQLite, Redis для сессий, checkpointer для многоходовых диалогов.