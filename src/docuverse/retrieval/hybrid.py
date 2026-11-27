"""Qdrant RRF with mandatory ACL/status prefilters and authoritative expansion."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal, Protocol
from uuid import NAMESPACE_URL, uuid5

from docuverse.ingestion.schemas import Chunk

from .embeddings import Embedding

SourceType = Literal["regulation", "quality_faq"]


@dataclass(frozen=True)
class AccessContext:
    """Only the server session may construct this, never a query or model output."""

    authenticated: bool
    identities: tuple[str, ...]


def _identities(identities: Sequence[str]) -> tuple[str, ...]:
    if isinstance(identities, (str, bytes)) or not identities:
        raise ValueError("Nonempty server identities are required")
    if any(
        not isinstance(i, str) or not i.strip() or i != i.strip() or "*" in i
        for i in identities
    ):
        raise ValueError("Empty or wildcard identities are forbidden")
    return tuple(dict.fromkeys(identities))


def build_filter(
    identities: Sequence[str],
    *,
    source_type: SourceType = "regulation",
    approved_knowledge_ids: Sequence[str] = (),
    doc_ids: Sequence[str] | None = None,
):
    from qdrant_client import models

    ids = _identities(identities)
    must = [
        models.FieldCondition(key="acl", match=models.MatchAny(any=list(ids))),
        models.FieldCondition(
            key="version_status", match=models.MatchValue(value="active")
        ),
        models.FieldCondition(key="revoked", match=models.MatchValue(value=False)),
        models.FieldCondition(
            key="source_type", match=models.MatchValue(value=source_type)
        ),
    ]
    if source_type == "quality_faq":
        if not approved_knowledge_ids or any(not k for k in approved_knowledge_ids):
            raise ValueError("Authoritatively INDEXED knowledge IDs are required")
        must.extend(
            [
                models.FieldCondition(
                    key="knowledge_id",
                    match=models.MatchAny(any=list(approved_knowledge_ids)),
                ),
                models.FieldCondition(
                    key="knowledge_status", match=models.MatchValue(value="INDEXED")
                ),
                models.FieldCondition(
                    key="is_current", match=models.MatchValue(value=True)
                ),
            ]
        )
    elif source_type != "regulation":
        raise ValueError("Unsupported source type")
    if doc_ids is not None:
        if (
            isinstance(doc_ids, (str, bytes))
            or not doc_ids
            or any(not isinstance(doc_id, str) or not doc_id.strip() for doc_id in doc_ids)
        ):
            raise ValueError("A nonempty valid document allowlist is required")
        must.append(
            models.FieldCondition(
                key="doc_id",
                match=models.MatchAny(any=sorted(set(doc_ids))),
            )
        )
    return models.Filter(must=must)


@dataclass(frozen=True)
class SourceRecord:
    chunk: Chunk
    source_type: SourceType = "regulation"
    revoked: bool = False
    knowledge_id: str | None = None
    knowledge_status: str | None = None
    is_current: bool = True


class SourceStore(Protocol):
    def get_chunk(self, chunk_id: str) -> SourceRecord | None: ...

    def get_parent(self, chunk_id: str) -> SourceRecord | None: ...


class Encoder(Protocol):
    def encode(self, texts: Sequence[str]) -> tuple[Embedding, ...]: ...


@dataclass
class RetrievalBudget:
    """One shared instance per server-side user turn, including retries."""

    queries_used: int = 0
    rounds_used: int = 0

    def consume(self, query_count: int, *, new_round: bool = True) -> None:
        if query_count < 1 or query_count + self.queries_used > 3:
            raise ValueError("Maximum three retrieval queries per turn")
        if new_round and self.rounds_used >= 2:
            raise ValueError("Maximum two retrieval rounds per turn")
        self.queries_used += query_count
        if new_round:
            self.rounds_used += 1


@dataclass(frozen=True)
class SearchHit:
    chunk: Chunk
    score: float
    source_type: SourceType


def _permitted(
    record: SourceRecord, ids: tuple[str, ...], source_type: SourceType
) -> bool:
    chunk = record.chunk
    if (
        record.source_type != source_type
        or record.revoked
        or chunk.version_status != "active"
        or not chunk.acl
        or any(not i or "*" in i for i in chunk.acl)
        or not set(ids).intersection(chunk.acl)
    ):
        return False
    return source_type == "regulation" or (
        bool(record.knowledge_id)
        and record.knowledge_status == "INDEXED"
        and record.is_current
    )


class HybridRetriever:
    def __init__(
        self,
        client,
        encoder: Encoder,
        source_store: SourceStore,
        *,
        collection: str = "regulatory_chunks",
        source_type: SourceType = "regulation",
        approved_knowledge_ids: Callable[[], Sequence[str]] | None = None,
    ) -> None:
        if source_type not in ("regulation", "quality_faq"):
            raise ValueError("Unsupported source type")
        self.client = client
        self.encoder = encoder
        self.source_store = source_store
        self.collection = collection
        self.source_type = source_type
        self.approved_knowledge_ids = approved_knowledge_ids

    def create_collection(self) -> None:
        from qdrant_client import models

        self.client.create_collection(
            collection_name=self.collection,
            vectors_config={
                "dense": models.VectorParams(size=1024, distance=models.Distance.COSINE)
            },
            sparse_vectors_config={"sparse": models.SparseVectorParams()},
        )

    def index(self, records: Sequence[SourceRecord]) -> None:
        from qdrant_client import models

        if not records:
            return
        if any(r.source_type != self.source_type for r in records):
            raise ValueError("Source type does not match collection")
        embeddings = self.encoder.encode([r.chunk.content for r in records])
        if len(embeddings) != len(records):
            raise ValueError("Embedding result count mismatch")
        points = []
        for record, embedding in zip(records, embeddings, strict=True):
            embedding.validate()
            chunk = record.chunk
            points.append(
                models.PointStruct(
                    id=str(uuid5(NAMESPACE_URL, chunk.chunk_id)),
                    vector={
                        "dense": list(embedding.dense),
                        "sparse": models.SparseVector(
                            indices=list(embedding.sparse_indices),
                            values=list(embedding.sparse_values),
                        ),
                    },
                    payload={
                        "chunk_id": chunk.chunk_id,
                        "doc_id": chunk.doc_id,
                        "locator": chunk.locator,
                        "acl": list(chunk.acl),
                        "version_status": chunk.version_status,
                        "revoked": record.revoked,
                        "source_type": record.source_type,
                        "knowledge_id": record.knowledge_id,
                        "knowledge_status": record.knowledge_status,
                        "is_current": record.is_current,
                    },
                )
            )
        self.client.upsert(collection_name=self.collection, points=points, wait=True)

    def search(
        self,
        queries: Sequence[str],
        context: AccessContext,
        *,
        budget: RetrievalBudget,
        doc_ids: Sequence[str] | None = None,
        new_round: bool = True,
    ) -> tuple[SearchHit, ...]:
        if not context.authenticated:
            return ()
        ids = _identities(context.identities)
        if isinstance(queries, (str, bytes)) or not queries:
            raise ValueError("A nonempty query list is required")
        if any(
            not isinstance(q, str) or not q.strip() or len(q) > 16000 for q in queries
        ):
            raise ValueError("Queries must be nonempty and at most 16000 characters")
        # Invalid access and exhausted budgets fail before embedding or retrieval.
        budget.consume(len(queries), new_round=new_round)
        approved_ids: Sequence[str] = ()
        if self.source_type == "quality_faq":
            if self.approved_knowledge_ids is None:
                return ()
            approved_ids = tuple(self.approved_knowledge_ids())
            if not approved_ids:
                return ()
        access_filter = build_filter(
            ids,
            source_type=self.source_type,
            approved_knowledge_ids=approved_ids,
            doc_ids=doc_ids,
        )
        from qdrant_client import models

        embeddings = self.encoder.encode(queries)
        if len(embeddings) != len(queries):
            raise ValueError("Embedding result count mismatch")
        candidates = {}
        for embedding in embeddings:
            embedding.validate()
            result = self.client.query_points(
                collection_name=self.collection,
                prefetch=[
                    models.Prefetch(
                        query=list(embedding.dense),
                        using="dense",
                        filter=access_filter,
                        limit=20,
                    ),
                    models.Prefetch(
                        query=models.SparseVector(
                            indices=list(embedding.sparse_indices),
                            values=list(embedding.sparse_values),
                        ),
                        using="sparse",
                        filter=access_filter,
                        limit=20,
                    ),
                ],
                query=models.FusionQuery(fusion=models.Fusion.RRF),
                query_filter=access_filter,
                limit=8,
                with_payload=True,
                with_vectors=False,
            )
            for point in result.points:
                chunk_id = (point.payload or {}).get("chunk_id")
                if not isinstance(chunk_id, str):
                    continue
                # Do not expose Qdrant payload/title/content before authoritative checks.
                child = self.source_store.get_chunk(chunk_id)
                if child is None or not _permitted(child, ids, self.source_type):
                    continue
                if doc_ids is not None and child.chunk.doc_id not in doc_ids:
                    continue
                parent = self.source_store.get_parent(chunk_id)
                if parent is None or not _permitted(parent, ids, self.source_type):
                    continue
                if (
                    parent.chunk.chunk_id,
                    parent.chunk.doc_id,
                    parent.chunk.locator,
                ) != (child.chunk.chunk_id, child.chunk.doc_id, child.chunk.locator):
                    continue
                if self.source_type == "quality_faq":
                    current_ids = (
                        set(self.approved_knowledge_ids())
                        if self.approved_knowledge_ids
                        else set()
                    )
                    if parent.knowledge_id not in current_ids:
                        continue
                key = (parent.chunk.doc_id, parent.chunk.locator)
                hit = SearchHit(parent.chunk, float(point.score), self.source_type)
                if key not in candidates or candidates[key].score < hit.score:
                    candidates[key] = hit
        return tuple(
            sorted(
                candidates.values(), key=lambda hit: (-hit.score, hit.chunk.chunk_id)
            )[:8]
        )
