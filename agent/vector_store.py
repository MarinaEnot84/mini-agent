import os
from functools import lru_cache
import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Filter,
    FieldCondition,
    MatchValue,
    Prefetch,
    FusionQuery,
    Fusion,
    SparseVector,
    Distance,
    VectorParams,
    SparseVectorParams,
    PointStruct,
    FilterSelector,
    PayloadSchemaType,
)

QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6335")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY") or None
QDRANT_PREFER_GRPC = os.getenv("QDRANT_PREFER_GRPC", "false").lower() == "true"
COLLECTION = os.getenv("QDRANT_COLLECTION", "mini_agent_docs")
DEFAULT_TENANT = os.getenv("DEFAULT_TENANT", "default")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
EMBEDDING_DIM = int(os.getenv("EMBEDDING_DIM", "384"))
SPARSE_MODEL = os.getenv("SPARSE_MODEL", "Qdrant/bm25")
BATCH_SIZE = int(os.getenv("EMBEDDING_BATCH_SIZE", "32"))


@lru_cache(maxsize=1)
def _client() -> QdrantClient:
    return QdrantClient(
        url=QDRANT_URL,
        api_key=QDRANT_API_KEY,
        prefer_grpc=QDRANT_PREFER_GRPC,
    )


@lru_cache(maxsize=1)
def _dense_model():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(EMBEDDING_MODEL)


@lru_cache(maxsize=1)
def _sparse_model():
    from fastembed import SparseTextEmbedding
    return SparseTextEmbedding(model_name=SPARSE_MODEL)

def _to_list(x):
    """tolist() для numpy-массива, list() для обычного списка."""
    return x.tolist() if hasattr(x, "tolist") else list(x)


def encode_dense(texts: list[str]) -> np.ndarray:
    vecs = _dense_model().encode(
        texts,
        normalize_embeddings=True,
        batch_size=BATCH_SIZE,
    )
    return np.asarray(vecs, dtype=np.float32)


def encode_sparse(texts: list[str]) -> list:
    return list(_sparse_model().embed(texts, batch_size=BATCH_SIZE))


def ensure_collection(collection: str | None = None) -> QdrantClient:
    collection = collection or COLLECTION
    client = _client()
    existing = {c.name for c in client.get_collections().collections}
    if collection not in existing:
        client.create_collection(
            collection_name=collection,
            vectors_config={
                "dense": VectorParams(
                    size=EMBEDDING_DIM,
                    distance=Distance.COSINE,
                ),
            },
            sparse_vectors_config={
                "sparse": SparseVectorParams(),
            },
        )
    for field_name, field_type in (
        ("source", PayloadSchemaType.KEYWORD),
        ("chunk", PayloadSchemaType.INTEGER),
        ("tenant_id", PayloadSchemaType.KEYWORD),
    ):
        try:
            client.create_payload_index(
                collection_name=collection,
                field_name=field_name,
                field_schema=field_type,
            )
        except Exception:
            pass
    return client


def delete_source(source: str, tenant_id: str, collection: str | None = None) -> None:
    collection = collection or COLLECTION
    ensure_collection(collection).delete(
        collection_name=collection,
        points_selector=FilterSelector(
            filter=Filter(
                must=[
                    FieldCondition(key="source", match=MatchValue(value=source)),
                    FieldCondition(key="tenant_id", match=MatchValue(value=tenant_id)),
                ]
            )
        ),
    )


def upsert_chunks(
    dense_vectors,
    sparse_vectors,
    metadatas: list[dict],
    ids: list[str],
    collection: str | None = None,
) -> None:
    collection = collection or COLLECTION
    points = []
    for i in range(len(ids)):
        sv = sparse_vectors[i]
        points.append(
            PointStruct(
                id=ids[i],
                vector={
                    "dense": dense_vectors[i],
                    "sparse": SparseVector(
                        indices=_to_list(sv.indices),
                        values=_to_list(sv.values),
                    ),
                },
                payload=metadatas[i],
            )
        )
    ensure_collection(collection).upsert(
        collection_name=collection,
        points=points,
    )


def search_docs(
    query_text: str,
    top_k: int = 3,
    source: str | None = None,
    tenant_id: str | None = None,
    hybrid: bool = True,
) -> str:
    """Гибридный поиск по Qdrant. Возвращает текст для LLM."""
    try:
        top_k = max(int(top_k), 3)
    except (TypeError, ValueError):
        top_k = 3
    if isinstance(hybrid, str):
        hybrid = hybrid.lower() == "true"

    tenant_id = tenant_id or DEFAULT_TENANT

    try:
        ensure_collection()

        dense = encode_dense([query_text])[0]
        sparse = encode_sparse([query_text])[0]

        conditions = [
            FieldCondition(key="tenant_id", match=MatchValue(value=tenant_id))
        ]
        if source:
            conditions.append(
                FieldCondition(key="source", match=MatchValue(value=source))
            )
        qfilter = Filter(must=conditions)

        client = _client()
        if hybrid:
            res = client.query_points(
                collection_name=COLLECTION,
                prefetch=[
                    Prefetch(query=dense, using="dense", limit=top_k * 4, filter=qfilter),
                    Prefetch(
                        query=SparseVector(
                            indices=_to_list(sparse.indices),
                            values=_to_list(sparse.values),
                        ),
                        using="sparse",
                        limit=top_k * 4,
                        filter=qfilter,
                    ),
                ],
                query=FusionQuery(fusion=Fusion.RRF),
                limit=top_k,
                query_filter=qfilter,
                with_payload=True,
            )
        else:
            res = client.query_points(
                collection_name=COLLECTION,
                query=dense,
                using="dense",
                limit=top_k,
                query_filter=qfilter,
                with_payload=True,
            )

        points = res.points
        if not points:
            return (
                f"No results for tenant={tenant_id}. "
                "Make sure documents were ingested (python -m agent.ingest data)."
            )

        lines = []
        for i, p in enumerate(points, 1):
            payload = p.payload or {}
            text = str(payload.get("text", ""))[:300]
            lines.append(
                f"[{i}] {payload.get('source')} "
                f"(chunk={payload.get('chunk')}, score={p.score:.4f}): {text}"
            )
        return "\n".join(lines)
    except Exception as e:
        return f"ERROR: {type(e).__name__}: {e}"