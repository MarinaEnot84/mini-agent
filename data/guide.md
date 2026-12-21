# mini-agent: руководство

## Назначение
mini-agent — CLI-агент с инструментами (tool calling) на OpenAI-совместимом API.
Поддерживает локальный запуск через Ollama.

## Инструменты
Доступны четыре инструмента: calculator, current_time, read_file, search_docs.

calculator — безопасная арифметика через AST (без eval). Разрешены +, -, *, /, ** и унарный минус.

current_time — текущее время в UTC в формате ISO 8601.

read_file — чтение UTF-8 файла из каталога sandbox. Защита от path traversal: путь после resolve() должен начинаться с sandbox.

search_docs — гибридный поиск по документации в Qdrant: dense MiniLM + sparse BM25, объединение через RRF (Reciprocal Rank Fusion). Параметр top_k по умолчанию 3; рекомендуется 3–5.

## Qdrant в этом проекте
Qdrant запускается в Docker через docker-compose.yml.
На хост проброшены порты: REST — 6335, gRPC — 6336.
Внутри контейнера Qdrant слушает стандартные 6333 и 6334.
Коллекция называется mini_agent_docs.
Векторы named: dense (384, Cosine) и sparse (BM25).
Payload-индексы: source (keyword), chunk (integer), tenant_id (keyword).

## Ингест
Документы из папки data загружаются командой python -m agent.ingest data.
Поддерживаются расширения .md, .txt, .py.
Chunking: 600 символов, overlap 80.
Идемпотентность: перед upsert старые чанки источника удаляются через FilterSelector по source и tenant_id.
Id точки — uuid5 от tenant_id:source:chunk_index.

## Агентный цикл
Агент работает в цикле до MAX_ITERATIONS = 8.
На каждом шаге LLM получает историю сообщений и список инструментов.
Если модель вернула tool_calls — инструменты выполняются, результаты добавляются как role: tool с tool_call_id.
Если tool_calls нет — это финальный ответ, цикл завершается.
При превышении лимита итераций stopped_reason = max_iterations.

## Трассировка
Каждый шаг фиксируется в Trace: thought, tool, args, result, latency_ms, tool_latency_ms.
Итог сохраняется в last_trace.json.
Анализ трасс: python -m agent.analyze_traces.

## Ollama и модель
Локальная модель запускается через Ollama на http://localhost:11434/v1.
В .env задаются LLM_BASE_URL, LLM_API_KEY=ollama, LLM_MODEL.
На CPU модель 7B отвечает медленно: около 20–30 секунд на LLM-вызов.