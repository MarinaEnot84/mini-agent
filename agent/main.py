import asyncio, json, sys
from dataclasses import asdict
from dotenv import load_dotenv

load_dotenv()

from agent.agent import run_agent


async def main():
    q = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else input("Вопрос: ")
    trace = await run_agent(q)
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


if __name__ == "__main__":
    asyncio.run(main())
