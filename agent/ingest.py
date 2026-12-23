import re
import uuid
from pathlib import Path

from agent.vector_store import (
    DEFAULT_TENANT,
    COLLECTION,
    encode_dense,
    encode_sparse,
    delete_source,
    ensure_collection,
    upsert_chunks,
)

SUPPORTED = {".md", ".txt", ".py"}
CHUNK_SIZE = 600
CHUNK_OVERLAP = 80


def _word_overlap(text: str, overlap: int) -> str:
    """Последние overlap символов текста, обрезанные по границе слова.
    Нужно, чтобы overlap не резал слово пополам (sandbox -> box)."""
    if len(text) <= overlap:
        return text
    tail = text[-overlap:]
    for i, ch in enumerate(tail):
        if ch.isspace():
            return tail[i + 1:].lstrip()
    return tail


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks: list[str] = []
    current = ""
    for p in paragraphs:
        if len(current) + len(p) + 2 <= chunk_size:
            current = (current + "\n\n" + p).strip()
        else:
            if current:
                chunks.append(current)
            if len(p) > chunk_size:
                sentences = re.split(r"(?<=[.!?])\s+", p)
                buf = ""
                for s in sentences:
                    if len(buf) + len(s) + 1 <= chunk_size:
                        buf = (buf + " " + s).strip()
                    else:
                        if buf:
                            chunks.append(buf)
                        buf = s
                if buf:
                    chunks.append(buf)
                current = ""
            else:
                current = p
    if current:
        chunks.append(current)
    if overlap and len(chunks) > 1:
        overlapped = [chunks[0]]
        for i in range(1, len(chunks)):
            ov = _word_overlap(chunks[i - 1], overlap)
            overlapped.append((ov + " " + chunks[i]).strip() if ov else chunks[i])
        return overlapped
    return chunks


def ingest_file(path: Path, tenant_id: str = DEFAULT_TENANT, collection: str | None = None) -> int:
    collection = collection or COLLECTION
    text = path.read_text(encoding="utf-8", errors="ignore")
    chunks = chunk_text(text)
    if not chunks:
        return 0

    dense = encode_dense(chunks)
    sparse = encode_sparse(chunks)

    ids = [
        str(uuid.uuid5(uuid.NAMESPACE_URL, f"{tenant_id}:{path}:{i}"))
        for i in range(len(chunks))
    ]
    metadatas = [
        {
            "source": str(path),
            "chunk": i,
            "text": chunks[i],
            "tenant_id": tenant_id,
        }
        for i in range(len(chunks))
    ]

    delete_source(str(path), tenant_id, collection)
    upsert_chunks(dense, sparse, metadatas, ids, collection)
    return len(chunks)


def ingest_dir(dir_path: str, tenant_id: str = DEFAULT_TENANT, collection: str | None = None) -> int:
    ensure_collection(collection)
    total = 0
    for p in Path(dir_path).rglob("*"):
        if p.is_file() and p.suffix.lower() in SUPPORTED:
            n = ingest_file(p, tenant_id, collection)
            print(f"ingested {p}: {n} chunks")
            total += n
    return total


if __name__ == "__main__":
    import sys
    target = sys.argv[1] if len(sys.argv) > 1 else "data"
    tenant = sys.argv[2] if len(sys.argv) > 2 else DEFAULT_TENANT
    n = ingest_dir(target, tenant_id=tenant)
    print(f"total chunks: {n}")