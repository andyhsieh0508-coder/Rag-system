from __future__ import annotations

import uuid
from datetime import datetime, time, timezone
from typing import Any, Iterable, Sequence

from news_rag.domain.models import (
    ArticleChunk,
    ChunkHit,
    ParentHit,
    ParentNode,
    SearchFilters,
)


class QdrantSearchIndex:
    """Qdrant-backed parent/child hybrid search index.

    Canonical articles and the indexing manifest remain in the article repository.
    Qdrant stores only rebuildable parent/child search documents.
    """

    _point_namespace = uuid.UUID("97650e75-477b-41b0-91be-a4dd29ac90e2")

    def __init__(
        self,
        *,
        url: str,
        vector_size: int,
        embedding_version: str,
        parent_collection: str,
        child_collection: str,
        api_key: str | None = None,
        timeout: float = 10.0,
        client: Any | None = None,
    ) -> None:
        if vector_size <= 0:
            raise ValueError("Qdrant vector_size must be positive")
        try:
            from qdrant_client import QdrantClient, models
        except ImportError as exc:
            raise RuntimeError(
                "qdrant-client is not installed; install the 'qdrant' extra"
            ) from exc

        self.models = models
        self.vector_size = vector_size
        self.embedding_version = embedding_version
        self.parent_collection = parent_collection
        self.child_collection = child_collection
        self.client = client or QdrantClient(
            url=url,
            api_key=api_key or None,
            timeout=timeout,
        )
        self.ensure_collections()

    def ensure_collections(self) -> None:
        self._ensure_collection(self.parent_collection)
        self._ensure_collection(self.child_collection)

    def health_check(self) -> None:
        self.client.get_collections()

    def reset(self) -> None:
        for collection in (self.parent_collection, self.child_collection):
            if self.client.collection_exists(collection):
                self.client.delete_collection(collection_name=collection)
        self.ensure_collections()

    def count_points(self) -> dict[str, int]:
        return {
            "parents": int(
                self.client.count(
                    collection_name=self.parent_collection, exact=True
                ).count
            ),
            "children": int(
                self.client.count(
                    collection_name=self.child_collection, exact=True
                ).count
            ),
        }

    def delete_article(self, article_id: str) -> None:
        selector = self.models.FilterSelector(
            filter=self.models.Filter(
                must=[
                    self.models.FieldCondition(
                        key="article_id",
                        match=self.models.MatchValue(value=article_id),
                    )
                ]
            )
        )
        for collection in (self.parent_collection, self.child_collection):
            self.client.delete(
                collection_name=collection,
                points_selector=selector,
                wait=True,
            )

    def upsert_parent(self, node: ParentNode, vector: Sequence[float]) -> None:
        self._validate_vector(vector)
        metadata = dict(node.metadata)
        payload = {
            **metadata,
            "article_id": node.article_id,
            "search_text": node.search_text,
            "node_type": "parent",
            "embedding_version": self.embedding_version,
        }
        self.client.upsert(
            collection_name=self.parent_collection,
            points=[
                self.models.PointStruct(
                    id=self._point_id("parent", node.article_id),
                    vector=list(vector),
                    payload=payload,
                )
            ],
            wait=True,
        )

    def upsert_children(
        self,
        chunks: Sequence[ArticleChunk],
        vectors: Sequence[Sequence[float]],
    ) -> None:
        if len(chunks) != len(vectors):
            raise ValueError("chunks and vectors must have equal lengths")
        points = []
        for chunk, vector in zip(chunks, vectors):
            self._validate_vector(vector)
            metadata = dict(chunk.metadata)
            title = str(metadata.get("title") or "")
            search_text = f"標題：{title}\n內容：{chunk.text}".strip()
            payload = {
                **metadata,
                "chunk_id": chunk.id,
                "article_id": chunk.article_id,
                "chunk_index": chunk.index,
                "text": chunk.text,
                "search_text": search_text,
                "start_offset": chunk.start_offset,
                "end_offset": chunk.end_offset,
                "node_type": "child",
                "embedding_version": self.embedding_version,
            }
            points.append(
                self.models.PointStruct(
                    id=self._point_id("child", chunk.id),
                    vector=list(vector),
                    payload=payload,
                )
            )
        if points:
            self.client.upsert(
                collection_name=self.child_collection,
                points=points,
                wait=True,
            )

    def search_parents(
        self,
        query_text: str,
        query_vector: Sequence[float],
        filters: SearchFilters,
        limit: int,
    ) -> list[ParentHit]:
        ranked = self._hybrid_query(
            self.parent_collection, query_text, query_vector, filters, limit
        )
        return [
            ParentHit(
                article_id=str(item["payload"]["article_id"]),
                search_text=str(item["payload"].get("search_text") or ""),
                score=item["rrf"],
                dense_score=item["dense"],
                lexical_score=item["lexical"],
                metadata=self._metadata(item["payload"]),
            )
            for item in ranked
        ]

    def search_children(
        self,
        query_text: str,
        query_vector: Sequence[float],
        filters: SearchFilters,
        limit: int,
    ) -> list[ChunkHit]:
        ranked = self._hybrid_query(
            self.child_collection, query_text, query_vector, filters, limit
        )
        return [
            ChunkHit(
                chunk_id=str(item["payload"]["chunk_id"]),
                article_id=str(item["payload"]["article_id"]),
                chunk_index=int(item["payload"]["chunk_index"]),
                text=str(item["payload"].get("text") or ""),
                score=item["rrf"],
                dense_score=item["dense"],
                lexical_score=item["lexical"],
                metadata=self._metadata(item["payload"]),
            )
            for item in ranked
        ]

    def get_adjacent_chunks(
        self, article_id: str, chunk_index: int, radius: int = 1
    ) -> list[ArticleChunk]:
        start = max(0, chunk_index - radius)
        end = chunk_index + radius
        must = [self._article_condition(article_id)]
        must.append(
            self.models.FieldCondition(
                key="chunk_index",
                range=self.models.Range(gte=start, lte=end),
            )
        )
        points = self._scroll_children(
            self.models.Filter(must=must), limit=2 * radius + 1
        )
        return sorted(
            (self._point_to_chunk(point) for point in points),
            key=lambda item: item.index,
        )

    def get_chunks(
        self, article_id: str, limit: int | None = None
    ) -> list[ArticleChunk]:
        requested = limit if limit is not None else 10_000
        points = self._scroll_children(
            self.models.Filter(must=[self._article_condition(article_id)]),
            limit=requested,
        )
        chunks = sorted(
            (self._point_to_chunk(point) for point in points),
            key=lambda item: item.index,
        )
        return chunks[:limit] if limit is not None else chunks

    def _ensure_collection(self, collection: str) -> None:
        if not self.client.collection_exists(collection):
            self.client.create_collection(
                collection_name=collection,
                vectors_config=self.models.VectorParams(
                    size=self.vector_size,
                    distance=self.models.Distance.COSINE,
                ),
            )
        info = self._validate_collection_size(collection)
        self._create_payload_indexes(collection, info)

    def _validate_collection_size(self, collection: str) -> Any:
        info = self.client.get_collection(collection_name=collection)
        vectors = info.config.params.vectors
        actual_size = getattr(vectors, "size", None)
        if actual_size is None and isinstance(vectors, dict):
            default_vector = vectors.get("") or next(iter(vectors.values()), None)
            actual_size = getattr(default_vector, "size", None)
        if int(actual_size or 0) != self.vector_size:
            raise ValueError(
                f"Qdrant collection {collection!r} uses vector size {actual_size}; "
                f"the embedding model produces {self.vector_size}. "
                "Use a new collection name or rebuild the collection."
            )
        return info

    def _create_payload_indexes(self, collection: str, info: Any) -> None:
        existing = set((getattr(info, "payload_schema", None) or {}).keys())
        schemas = {
            "article_id": self.models.PayloadSchemaType.KEYWORD,
            "source": self.models.PayloadSchemaType.KEYWORD,
            "published_at": self.models.PayloadSchemaType.DATETIME,
            "entities": self.models.PayloadSchemaType.KEYWORD,
            "chunk_index": self.models.PayloadSchemaType.INTEGER,
        }
        for field_name, schema in schemas.items():
            if field_name in existing:
                continue
            self.client.create_payload_index(
                collection_name=collection,
                field_name=field_name,
                field_schema=schema,
                wait=True,
            )
        if "search_text" not in existing:
            self.client.create_payload_index(
                collection_name=collection,
                field_name="search_text",
                field_schema=self.models.TextIndexParams(
                    type=self.models.TextIndexType.TEXT,
                    tokenizer=self.models.TokenizerType.MULTILINGUAL,
                    lowercase=True,
                    scoring=True,
                ),
                wait=True,
            )

    def _hybrid_query(
        self,
        collection: str,
        query_text: str,
        query_vector: Sequence[float],
        filters: SearchFilters,
        limit: int,
    ) -> list[dict[str, Any]]:
        if limit <= 0:
            return []
        self._validate_vector(query_vector)
        query_filter = self._build_filter(filters)
        candidate_limit = max(limit * 2, limit)
        dense = self.client.query_points(
            collection_name=collection,
            query=list(query_vector),
            query_filter=query_filter,
            limit=candidate_limit,
            with_payload=True,
        ).points
        lexical = []
        if query_text.strip():
            lexical = self.client.query_points(
                collection_name=collection,
                query=self.models.TextQuery(text=query_text),
                using="search_text",
                query_filter=query_filter,
                limit=candidate_limit,
                with_payload=True,
            ).points
        return self._fuse_results(dense, lexical)[:limit]

    @staticmethod
    def _fuse_results(
        dense: Iterable[Any], lexical: Iterable[Any]
    ) -> list[dict[str, Any]]:
        fused: dict[str, dict[str, Any]] = {}
        for label, points in (("dense", dense), ("lexical", lexical)):
            for rank, point in enumerate(points, start=1):
                key = str(point.id)
                item = fused.setdefault(
                    key,
                    {
                        "payload": dict(point.payload or {}),
                        "dense": 0.0,
                        "lexical": 0.0,
                        "rrf": 0.0,
                    },
                )
                item[label] = float(point.score)
                item["rrf"] += 1.0 / (60.0 + rank)
        return sorted(fused.values(), key=lambda item: item["rrf"], reverse=True)

    def _build_filter(self, filters: SearchFilters) -> Any | None:
        must = []
        if filters.sources:
            must.append(
                self.models.FieldCondition(
                    key="source",
                    match=self.models.MatchAny(any=list(filters.sources)),
                )
            )
        if filters.entities:
            must.append(
                self.models.FieldCondition(
                    key="entities",
                    match=self.models.MatchAny(any=list(filters.entities)),
                )
            )
        if filters.start_date or filters.end_date:
            gte = (
                datetime.combine(filters.start_date, time.min, tzinfo=timezone.utc)
                if filters.start_date
                else None
            )
            lte = (
                datetime.combine(filters.end_date, time.max, tzinfo=timezone.utc)
                if filters.end_date
                else None
            )
            must.append(
                self.models.FieldCondition(
                    key="published_at",
                    range=self.models.DatetimeRange(gte=gte, lte=lte),
                )
            )
        return self.models.Filter(must=must) if must else None

    def _scroll_children(self, query_filter: Any, limit: int) -> list[Any]:
        points, _ = self.client.scroll(
            collection_name=self.child_collection,
            scroll_filter=query_filter,
            limit=max(1, limit),
            with_payload=True,
            with_vectors=False,
        )
        return list(points)

    def _article_condition(self, article_id: str) -> Any:
        return self.models.FieldCondition(
            key="article_id",
            match=self.models.MatchValue(value=article_id),
        )

    @staticmethod
    def _metadata(payload: dict[str, Any]) -> dict[str, Any]:
        return {
            key: payload.get(key)
            for key in ("title", "source", "published_at", "url", "entities")
        }

    def _point_to_chunk(self, point: Any) -> ArticleChunk:
        payload = dict(point.payload or {})
        return ArticleChunk(
            id=str(payload["chunk_id"]),
            article_id=str(payload["article_id"]),
            index=int(payload["chunk_index"]),
            text=str(payload.get("text") or ""),
            start_offset=int(payload.get("start_offset") or 0),
            end_offset=int(payload.get("end_offset") or 0),
            metadata=self._metadata(payload),
        )

    def _validate_vector(self, vector: Sequence[float]) -> None:
        if len(vector) != self.vector_size:
            raise ValueError(
                f"expected a {self.vector_size}-dimensional vector, got {len(vector)}"
            )

    @classmethod
    def _point_id(cls, kind: str, source_id: str) -> str:
        return str(uuid.uuid5(cls._point_namespace, f"{kind}:{source_id}"))
