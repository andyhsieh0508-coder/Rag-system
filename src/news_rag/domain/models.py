from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime
from enum import Enum
from typing import Any


NO_RELEVANT_DATA_ANSWER = "目前資料庫沒有符合問題條件的相關新聞資料。"


class QueryType(str, Enum):
    FACT = "fact"
    SEARCH = "search"
    SUMMARY = "summary"
    UNSUPPORTED = "unsupported"


class EvidenceStatus(str, Enum):
    SUFFICIENT = "sufficient"
    INSUFFICIENT = "insufficient"
    CONFLICTING = "conflicting"


@dataclass(frozen=True)
class SearchFilters:
    start_date: date | None = None
    end_date: date | None = None
    sources: tuple[str, ...] = ()
    entities: tuple[str, ...] = ()


@dataclass
class Article:
    id: str
    title: str
    content: str
    source: str = ""
    published_at: datetime | None = None
    url: str = ""
    lead: str = ""
    content_hash: str = ""
    updated_at: datetime | None = None


@dataclass(frozen=True)
class ParentNode:
    article_id: str
    search_text: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ArticleChunk:
    id: str
    article_id: str
    index: int
    text: str
    start_offset: int = 0
    end_offset: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class QueryPlan:
    original_question: str
    search_text: str
    query_type: QueryType
    filters: SearchFilters = field(default_factory=SearchFilters)
    entities: tuple[str, ...] = ()
    events: tuple[str, ...] = ()
    sort: str = "relevance"


@dataclass(frozen=True)
class ParentHit:
    article_id: str
    search_text: str
    score: float
    dense_score: float = 0.0
    lexical_score: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ChunkHit:
    chunk_id: str
    article_id: str
    chunk_index: int
    text: str
    score: float
    dense_score: float = 0.0
    lexical_score: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RerankDocument:
    id: str
    article_id: str
    text: str
    retrieval_score: float
    chunk_index: int = 0


@dataclass(frozen=True)
class RerankResult:
    document: RerankDocument
    score: float


@dataclass
class ArticleCandidate:
    article_id: str
    fused_score: float
    parent_hit: ParentHit | None = None
    child_hits: list[ChunkHit] = field(default_factory=list)


@dataclass
class Evidence:
    article_id: str
    title: str
    source: str
    published_at: datetime | None
    url: str
    chunks: list[ArticleChunk]
    score: float
    full_content: str = ""

    @property
    def text(self) -> str:
        body = "\n".join(chunk.text for chunk in self.chunks)
        return f"標題：{self.title}\n{body}".strip()


@dataclass(frozen=True)
class Citation:
    article_id: str
    title: str
    source: str
    published_at: datetime | None
    url: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "article_id": self.article_id,
            "title": self.title,
            "source": self.source,
            "published_at": self.published_at.isoformat() if self.published_at else None,
            "url": self.url,
        }


@dataclass
class RetrievalResult:
    candidates: list[ArticleCandidate]
    evidence: list[Evidence]
    parent_hit_count: int = 0
    child_hit_count: int = 0


@dataclass
class AnswerResult:
    request_id: str
    answer: str
    query_type: QueryType
    evidence_status: EvidenceStatus
    citations: list[Citation]
    latency_ms: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "answer": self.answer,
            "query_type": self.query_type.value,
            "evidence_status": self.evidence_status.value,
            "citations": [citation.to_dict() for citation in self.citations],
            "latency_ms": self.latency_ms,
        }


@dataclass(frozen=True)
class SyncCursor:
    updated_at: str
    article_id: int


@dataclass(frozen=True)
class SourceStatus:
    path: str
    article_count: int
    indexable_count: int
    latest_article_id: int | None = None
    latest_updated_at: str | None = None


@dataclass(frozen=True)
class SourceBatch:
    articles: tuple[Article, ...]
    next_cursor: SyncCursor | None
    has_more: bool


@dataclass(frozen=True)
class SyncResult:
    mode: str
    synced_articles: int
    indexed_articles: int
    batches: int
    cursor: SyncCursor | None


class NewsRAGError(Exception):
    """Base error for expected application failures."""


class InvalidQueryError(NewsRAGError):
    pass


class RepositoryUnavailableError(NewsRAGError):
    pass


class SearchIndexUnavailableError(NewsRAGError):
    pass


class ModelUnavailableError(NewsRAGError):
    pass

