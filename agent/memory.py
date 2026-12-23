import sqlite3
import uuid
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

from qdrant_client.models import (
    Distance, VectorParams, PointStruct, Filter, FieldCondition, MatchValue,
)

from agent.vector_store import _client, encode_dense

DB_PATH = Path("mini_agent.db")
HISTORY_COLLECTION = "chat_history"


def _conn():
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    with _conn() as conn:
        conn.executescript("""
        CREATE TABLE IF NOT EXISTS sessions (
            session_id TEXT PRIMARY KEY,
            created_at TEXT NOT NULL,
            summary TEXT
        );
        CREATE TABLE IF NOT EXISTS messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT NOT NULL,
            role TEXT NOT NULL,
            content TEXT NOT NULL,
            created_at TEXT NOT NULL
        );
        """)


def ensure_session(session_id: str):
    init_db()
    with _conn() as conn:
        conn.execute(
            "INSERT OR IGNORE INTO sessions (session_id, created_at) VALUES (?, ?)",
            (session_id, datetime.now(timezone.utc).isoformat()),
        )


def append_message(session_id: str, role: str, content: str):
    ensure_session(session_id)
    with _conn() as conn:
        conn.execute(
            "INSERT INTO messages (session_id, role, content, created_at) VALUES (?, ?, ?, ?)",
            (session_id, role, content, datetime.now(timezone.utc).isoformat()),
        )


def get_messages(session_id: str) -> list[dict]:
    init_db()
    with _conn() as conn:
        rows = conn.execute(
            "SELECT role, content FROM messages WHERE session_id = ? ORDER BY id",
            (session_id,),
        ).fetchall()
    return [{"role": r["role"], "content": r["content"]} for r in rows]


def get_summary(session_id: str) -> str | None:
    init_db()
    with _conn() as conn:
        row = conn.execute(
            "SELECT summary FROM sessions WHERE session_id = ?", (session_id,)
        ).fetchone()
        return row["summary"] if row else None


def set_summary(session_id: str, summary: str):
    ensure_session(session_id)
    with _conn() as conn:
        conn.execute(
            "UPDATE sessions SET summary = ? WHERE session_id = ?",
            (summary, session_id),
        )


def get_history(session_id: str, window: int = 8) -> list[dict]:
    init_db()
    with _conn() as conn:
        row = conn.execute(
            "SELECT summary FROM sessions WHERE session_id = ?", (session_id,)
        ).fetchone()
        summary = row["summary"] if row else None
        rows = conn.execute(
            "SELECT role, content FROM messages WHERE session_id = ? ORDER BY id DESC LIMIT ?",
            (session_id, window),
        ).fetchall()
    history = []
    if summary:
        history.append({"role": "system", "content": f"Краткое содержание прошлого диалога:\n{summary}"})
    history.extend({"role": r["role"], "content": r["content"]} for r in reversed(rows))
    return history


# ---------- Qdrant chat_history: retrieval over history ----------

@lru_cache(maxsize=1)
def _ensure_history_collection() -> bool:
    client = _client()
    existing = {c.name for c in client.get_collections().collections}
    if HISTORY_COLLECTION not in existing:
        client.create_collection(
            collection_name=HISTORY_COLLECTION,
            vectors_config=VectorParams(size=384, distance=Distance.COSINE),
        )
    try:
        client.create_payload_index(
            collection_name=HISTORY_COLLECTION,
            field_name="session_id",
            field_schema="keyword",
        )
    except Exception:
        pass
    return True


def add_history_message(session_id: str, role: str, text: str) -> None:
    try:
        _ensure_history_collection()
        vec = encode_dense([text])[0]
        point = PointStruct(
            id=str(uuid.uuid4()),
            vector=vec,
            payload={
                "session_id": session_id,
                "role": role,
                "text": text,
                "created_at": datetime.now(timezone.utc).isoformat(),
            },
        )
        _client().upsert(collection_name=HISTORY_COLLECTION, points=[point])
    except Exception:
        pass


def search_history(session_id: str, query: str, top_k: int = 3) -> list[dict]:
    try:
        _ensure_history_collection()
        vec = encode_dense([query])[0]
        qfilter = Filter(
            must=[FieldCondition(key="session_id", match=MatchValue(value=session_id))]
        )
        res = _client().query_points(
            collection_name=HISTORY_COLLECTION,
            query=vec,
            limit=top_k,
            query_filter=qfilter,
            with_payload=True,
        )
        return [
            {"role": p.payload.get("role"), "text": p.payload.get("text"), "score": p.score}
            for p in res.points
        ]
    except Exception:
        return []


async def maybe_summarize(session_id: str, llm_call, threshold: int = 16, keep: int = 8) -> None:
    msgs = get_messages(session_id)
    if len(msgs) <= threshold:
        return
    old = msgs[:-keep]
    text = "\n".join(f"{m['role']}: {m['content']}" for m in old)
    summary = await llm_call(
        "Сожми диалог ниже в 3–5 предложениях, сохрани факты и решения:\n\n" + text
    )
    if summary:
        set_summary(session_id, summary)