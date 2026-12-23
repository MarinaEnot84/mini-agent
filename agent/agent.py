import json
import time
from dataclasses import dataclass, field

from agent.llm import chat
from agent.tools import TOOLS
from agent.memory import search_history

MAX_ITERATIONS = 8

SYSTEM = """Ты — ассистент с инструментами. Отвечай кратко и по делу.
- Используй инструменты, когда нужен точный результат (арифметика, время, чтение файлов, поиск по документации).
- Для вопросов про документацию — сначала search_docs с top_k=3 или больше, потом отвечай по найденному.
- Отвечай ТОЛЬКО на основе фрагментов, которые вернул search_docs.
- Если во фрагментах нет прямого ответа на вопрос — скажи «В документации нет ответа на этот вопрос» и НЕ используй общие знания.
- Не додумывай числа, порты и названия, если их нет в контексте.
- Не выдумывай результаты инструментов — дождись их вызова.
- Если инструмент вернул ошибку, попробуй другой способ или честно скажи, что не получилось.
- В финальном ответе не упоминай JSON и внутренние детали."""


@dataclass
class Step:
    thought: str | None = None
    tool: str | None = None
    args: dict | None = None
    result: str | None = None
    latency_ms: int = 0
    tool_latency_ms: int = 0


@dataclass
class Trace:
    question: str
    steps: list[Step] = field(default_factory=list)
    answer: str = ""
    total_ms: int = 0
    iterations: int = 0
    stopped_reason: str = ""


def _coerce_args(name: str, args: dict) -> dict:
    if not isinstance(args, dict):
        return {}
    if name == "search_docs":
        if "top_k" in args:
            try:
                args["top_k"] = max(int(args["top_k"]), 3)
            except (TypeError, ValueError):
                args["top_k"] = 3
        if "hybrid" in args:
            v = args["hybrid"]
            args["hybrid"] = v if isinstance(v, bool) else str(v).lower() == "true"
    return args


async def run_agent(question: str, history: list[dict] | None = None) -> Trace:
    trace = Trace(question=question)
    t0 = time.time()

    messages: list[dict] = [{"role": "system", "content": SYSTEM}]
    if history:
        messages.extend(history)
    messages.append({"role": "user", "content": question})

    if history and any(m.get("role") == "user" for m in history):
        try:
            session_msgs = [m for m in history if m.get("role") in ("user", "assistant")]
            if session_msgs:
                session_id = getattr(run_agent, "_session_id", None)
                if session_id:
                    hits = search_history(session_id, question, top_k=3)
                    if hits:
                        text = "\n".join(f"{h['role']}: {h['text']}" for h in hits)
                        messages.append({"role": "system", "content": f"Релевантные фрагменты прошлого диалога:\n{text}"})
        except Exception:
            pass

    messages.append({"role": "user", "content": question})
    schemas = [t["schema"] for t in TOOLS.values()]

    for it in range(1, MAX_ITERATIONS + 1):
        trace.iterations = it
        st = time.time()
        resp = await chat(messages, tools=schemas)
        msg = resp.choices[0].message
        step = Step(
            thought=msg.content if msg.tool_calls else None,
            latency_ms=int((time.time() - st) * 1000),
        )
        assistant_msg: dict = {"role": "assistant", "content": msg.content or ""}
        if msg.tool_calls:
            assistant_msg["tool_calls"] = [tc.model_dump() for tc in msg.tool_calls]
        messages.append(assistant_msg)

        if not msg.tool_calls:
            trace.answer = msg.content or ""
            trace.steps.append(step)
            trace.stopped_reason = "final_answer"
            break

        for tc in msg.tool_calls:
            name = tc.function.name
            try:
                args = json.loads(tc.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {}

            if name not in TOOLS:
                result = f"ERROR: unknown tool {name}"
            else:
                tool_started = time.time()
                try:
                    args = _coerce_args(name, args)
                    result = TOOLS[name]["fn"](**args)
                except Exception as e:
                    result = f"ERROR: {type(e).__name__}: {e}"
                step.tool_latency_ms = int((time.time() - tool_started) * 1000)

            step.tool = name
            step.args = args
            step.result = str(result)
            messages.append(
                {"role": "tool", "tool_call_id": tc.id, "content": str(result)}
            )

        trace.steps.append(step)
    else:
        trace.stopped_reason = "max_iterations"
        trace.answer = "Не удалось завершить за отведённое число шагов."

    trace.total_ms = int((time.time() - t0) * 1000)
    return trace