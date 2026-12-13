from __future__ import annotations

from datetime import datetime
from typing import Protocol, Sequence

from .models import (
    Article,
    ArticleChunk,
    ChunkHit,
    ParentHit,
    ParentNode,
    RerankDocument,
    RerankResult,
    SearchFilters,
    SourceBatch,
    SourceStatus,
    SyncCursor,
)


class ArticleRepository(Protocol):
    def upsert(self, article: Article) -> None: ...

    def get(self, article_id: str) -> Article | None: ...

    def get_many(self, article_ids: Sequence[str]) -> list[Article]: ...

    def list_changed(
        self, limit: int = 100, embedding_version: str | None = None
    ) -> list[Article]: ...

    def mark_indexed(
        self, article_id: str, content_hash: str, embedding_version: str
    ) -> None: ...

    def reset_index_status(self) -> None: ...


class NewsSource(Protocol):
    def check(self) -> SourceStatus: ...

    def list_articles(
        self, cursor: SyncCursor | None = None, limit: int = 500
    ) -> SourceBatch: ...


class SyncStateRepository(Protocol):
    def get_sync_cursor(self, source_name: str) -> SyncCursor | None: ...

    def save_sync_cursor(self, source_name: str, cursor: SyncCursor) -> None: ...

    def clear_sync_cursor(self, source_name: str) -> None: ...


class SearchIndex(Protocol):
    def reset(self) -> None: ...

    def upsert_parent(self, node: ParentNode, vector: Sequence[float]) -> None: ...

    def upsert_children(
        self, chunks: Sequence[ArticleChunk], vectors: Sequence[Sequence[float]]
    ) -> None: ...

    def delete_article(self, article_id: str) -> None: ...

    def search_parents(
        self,
        query_text: str,
        query_vector: Sequence[float],
        filters: SearchFilters,
        limit: int,
    ) -> list[ParentHit]: ...

    def search_children(
        self,
        query_text: str,
        query_vector: Sequence[float],
        filters: SearchFilters,
        limit: int,
    ) -> list[ChunkHit]: ...

    def get_adjacent_chunks(
        self, article_id: str, chunk_index: int, radius: int = 1
    ) -> list[ArticleChunk]: ...

    def get_chunks(self, article_id: str, limit: int | None = None) -> list[ArticleChunk]: ...


class EmbeddingModel(Protocol):
    @property
    def dimension(self) -> int: ...

    @property
    def version(self) -> str: ...

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class Reranker(Protocol):
    def rerank(
        self, query: str, documents: Sequence[RerankDocument]
    ) -> list[RerankResult]: ...


class AnswerModel(Protocol):
    def generate(self, question: str, evidence_text: str) -> str: ...

