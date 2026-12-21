import os
from openai import AsyncOpenAI

client = AsyncOpenAI(
    base_url=os.getenv("LLM_BASE_URL", "http://localhost:11434/v1"),
    api_key=os.getenv("LLM_API_KEY", "ollama"),
)


def _model() -> str:
    return os.getenv("LLM_MODEL", "qwen2.5:7b")


async def chat(messages, tools=None, temperature=0.2):
    kwargs = {
        "model": _model(),
        "messages": messages,
        "temperature": temperature,
    }
    if tools:
        kwargs["tools"] = tools
    return await client.chat.completions.create(**kwargs)