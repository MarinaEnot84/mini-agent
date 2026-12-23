import argparse
import asyncio
import json
from dataclasses import asdict

from agent.agent import run_agent
from agent.llm import chat
from agent.memory import (
    append_message, get_history, add_history_message, maybe_summarize,
)


async def _summarize_llm(prompt: str) -> str:
    resp = await chat([{"role": "user", "content": prompt}])
    return resp.choices[0].message.content or ""


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("question", nargs="*")
    parser.add_argument("--session", default="cli")
    parser.add_argument("--summarize", action="store_true", help="Сжимать старые сообщения в summary")
    parser.add_argument("--retrieval", action="store_true", help="Retrieval over history (Qdrant chat_history)")
    args = parser.parse_args()

    q = " ".join(args.question) if args.question else input("Вопрос: ")

    run_agent._session_id = args.session  # для retrieval over history в run_agent

    history = get_history(args.session, window=8)
    if args.retrieval:
        from agent.memory import search_history
        hits = search_history(args.session, q, top_k=3)
        if hits:
            text = "\n".join(f"{h['role']}: {h['text']}" for h in hits)
            history.append({"role": "system", "content": f"Релевантные фрагменты прошлого диалога:\n{text}"})

    append_message(args.session, "user", q)
    add_history_message(args.session, "user", q)

    trace = await run_agent(q, history=history)

    append_message(args.session, "assistant", trace.answer)
    add_history_message(args.session, "assistant", trace.answer)

    print(f"\n=== Ответ ===\n{trace.answer}\n")
    print(f"=== Трасса: {trace.iterations} итераций, {trace.total_ms} мс, {trace.stopped_reason} ===")
    for i, s in enumerate(trace.steps, 1):
        print(f"Шаг {i} ({s.latency_ms} мс):")
        if s.thought:
            print(f"  thought: {s.thought[:200]}")
        if s.tool:
            print(f"  tool: {s.tool}({s.args}) -> {s.result[:200] if s.result else None}")

    with open("last_trace.json", "w", encoding="utf-8") as f:
        json.dump(asdict(trace), f, ensure_ascii=False, indent=2)

    if args.summarize:
        await maybe_summarize(args.session, _summarize_llm)


if __name__ == "__main__":
    asyncio.run(main())