from __future__ import annotations

import json
import math
import sqlite3
from collections import Counter
from contextlib import contextmanager
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

from news_rag.domain.models import (
    Article,
    ArticleChunk,
    ChunkHit,
    ParentHit,
    ParentNode,
    SearchFilters,
    SyncCursor,
)
from news_rag.text import tokenize


class SQLiteStore:
    """Local canonical article store and rebuildable hybrid search index."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._memory_connection: sqlite3.Connection | None = None
        if str(self.path) == ":memory:":
            self._memory_connection = sqlite3.connect(":memory:")
        else:
            self.path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = self._memory_connection or sqlite3.connect(self.path)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA journal_mode = WAL")
        return connection

    @contextmanager
    def _connection(self):
        connection = self._connect()
        try:
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            if connection is not self._memory_connection:
                connection.close()

    def _initialize(self) -> None:
        with self._connection() as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS articles (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    content TEXT NOT NULL,
                    lead TEXT NOT NULL DEFAULT '',
                    source TEXT NOT NULL DEFAULT '',
                    published_at TEXT,
                    url TEXT NOT NULL DEFAULT '',
                    content_hash TEXT NOT NULL,
                    index_status TEXT NOT NULL DEFAULT 'pending',
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS index_manifest (
                    article_id TEXT PRIMARY KEY,
                    content_hash TEXT NOT NULL,
                    embedding_version TEXT NOT NULL,
                    indexed_at TEXT NOT NULL,
                    FOREIGN KEY(article_id) REFERENCES articles(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS parents (
                    article_id TEXT PRIMARY KEY,
                    search_text TEXT NOT NULL,
                    vector_json TEXT NOT NULL,
                    source TEXT NOT NULL DEFAULT '',
                    published_at TEXT,
                    entities_json TEXT NOT NULL DEFAULT '[]',
                    metadata_json TEXT NOT NULL,
                    FOREIGN KEY(article_id) REFERENCES articles(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS chunks (
                    chunk_id TEXT PRIMARY KEY,
                    article_id TEXT NOT NULL,
                    chunk_index INTEGER NOT NULL,
                    text TEXT NOT NULL,
                    start_offset INTEGER NOT NULL,
                    end_offset INTEGER NOT NULL,
                    vector_json TEXT NOT NULL,
                    source TEXT NOT NULL DEFAULT '',
                    published_at TEXT,
                    entities_json TEXT NOT NULL DEFAULT '[]',
                    metadata_json TEXT NOT NULL,
                    UNIQUE(article_id, chunk_index),
                    FOREIGN KEY(article_id) REFERENCES articles(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS sync_state (
                    source_name TEXT PRIMARY KEY,
                    cursor_updated_at TEXT NOT NULL,
                    cursor_article_id INTEGER NOT NULL,
                    synced_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_articles_updated ON articles(updated_at, id);
                CREATE INDEX IF NOT EXISTS idx_chunks_article ON chunks(article_id, chunk_index);
                CREATE INDEX IF NOT EXISTS idx_chunks_date ON chunks(published_at);
                CREATE INDEX IF NOT EXISTS idx_parents_date ON parents(published_at);
                """
            )

    # ArticleRepository implementation
    def upsert(self, article: Article) -> None:
        updated_at = article.updated_at or datetime.now(timezone.utc)
        published_at = article.published_at.isoformat() if article.published_at else None
        with self._connection() as connection:
            current = connection.execute(
                "SELECT content_hash FROM articles WHERE id = ?", (article.id,)
            ).fetchone()
            status = (
                "indexed"
                if current and current["content_hash"] == article.content_hash
                else "pending"
            )
            connection.execute(
                """
                INSERT INTO articles (
                    id, title, content, lead, source, published_at, url,
                    content_hash, index_status, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    title=excluded.title,
                    content=excluded.content,
                    lead=excluded.lead,
                    source=excluded.source,
                    published_at=excluded.published_at,
                    url=excluded.url,
                    content_hash=excluded.content_hash,
                    index_status=CASE
                        WHEN articles.content_hash = excluded.content_hash
                        THEN articles.index_status ELSE 'pending' END,
                    updated_at=excluded.updated_at
                """,
                (
                    article.id,
                    article.title,
                    article.content,
                    article.lead,
                    article.source,
                    published_at,
                    article.url,
                    article.content_hash,
                    status,
                    updated_at.isoformat(),
                ),
            )

    def get(self, article_id: str) -> Article | None:
        with self._connection() as connection:
            row = connection.execute(
                "SELECT * FROM articles WHERE id = ?", (article_id,)
            ).fetchone()
        return self._row_to_article(row) if row else None

    def get_many(self, article_ids: Sequence[str]) -> list[Article]:
        if not article_ids:
            return []
        placeholders = ",".join("?" for _ in article_ids)
        with self._connection() as connection:
            rows = connection.execute(
                f"SELECT * FROM articles WHERE id IN ({placeholders})", tuple(article_ids)
            ).fetchall()
        by_id = {row["id"]: self._row_to_article(row) for row in rows}
        return [by_id[article_id] for article_id in article_ids if article_id in by_id]

    def list_changed(
        self, limit: int = 100, embedding_version: str | None = None
    ) -> list[Article]:
        with self._connection() as connection:
            rows = connection.execute(
                """
                SELECT a.*
                FROM articles a
                LEFT JOIN index_manifest m ON m.article_id = a.id
                WHERE a.index_status != 'indexed'
                   OR m.article_id IS NULL
                   OR m.content_hash != a.content_hash
                   OR (? IS NOT NULL AND m.embedding_version != ?)
                ORDER BY a.updated_at, a.id
                LIMIT ?
                """,
                (embedding_version, embedding_version, limit),
            ).fetchall()
        return [self._row_to_article(row) for row in rows]

    def mark_indexed(
        self, article_id: str, content_hash: str, embedding_version: str
    ) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._connection() as connection:
            connection.execute(
                """
                INSERT INTO index_manifest (
                    article_id, content_hash, embedding_version, indexed_at
                ) VALUES (?, ?, ?, ?)
                ON CONFLICT(article_id) DO UPDATE SET
                    content_hash=excluded.content_hash,
                    embedding_version=excluded.embedding_version,
                    indexed_at=excluded.indexed_at
                """,
                (article_id, content_hash, embedding_version, now),
            )
            connection.execute(
                "UPDATE articles SET index_status = 'indexed' WHERE id = ?",
                (article_id,),
            )

    def reset_index_status(self) -> None:
        with self._connection() as connection:
            connection.execute("UPDATE articles SET index_status = 'pending'")
            connection.execute("DELETE FROM index_manifest")
            connection.execute("DELETE FROM chunks")
            connection.execute("DELETE FROM parents")

    # SyncStateRepository implementation
    def get_sync_cursor(self, source_name: str) -> SyncCursor | None:
        with self._connection() as connection:
            row = connection.execute(
                "SELECT cursor_updated_at, cursor_article_id "
                "FROM sync_state WHERE source_name = ?",
                (source_name,),
            ).fetchone()
        if not row:
            return None
        return SyncCursor(
            updated_at=row["cursor_updated_at"],
            article_id=int(row["cursor_article_id"]),
        )

    def save_sync_cursor(self, source_name: str, cursor: SyncCursor) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._connection() as connection:
            connection.execute(
                """
                INSERT INTO sync_state (
                    source_name, cursor_updated_at, cursor_article_id, synced_at
                ) VALUES (?, ?, ?, ?)
                ON CONFLICT(source_name) DO UPDATE SET
                    cursor_updated_at=excluded.cursor_updated_at,
                    cursor_article_id=excluded.cursor_article_id,
                    synced_at=excluded.synced_at
                """,
                (source_name, cursor.updated_at, cursor.article_id, now),
            )

    def clear_sync_cursor(self, source_name: str) -> None:
        with self._connection() as connection:
            connection.execute(
                "DELETE FROM sync_state WHERE source_name = ?", (source_name,)
            )

    # SearchIndex implementation
    def reset(self) -> None:
        with self._connection() as connection:
            connection.execute("DELETE FROM chunks")
            connection.execute("DELETE FROM parents")

    def delete_article(self, article_id: str) -> None:
        with self._connection() as connection:
            connection.execute("DELETE FROM chunks WHERE article_id = ?", (article_id,))
            connection.execute("DELETE FROM parents WHERE article_id = ?", (article_id,))

    def upsert_parent(self, node: ParentNode, vector: Sequence[float]) -> None:
        metadata = node.metadata
        with self._connection() as connection:
            connection.execute(
                """
                INSERT INTO parents (
                    article_id, search_text, vector_json, source, published_at,
                    entities_json, metadata_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(article_id) DO UPDATE SET
                    search_text=excluded.search_text,
                    vector_json=excluded.vector_json,
                    source=excluded.source,
                    published_at=excluded.published_at,
                    entities_json=excluded.entities_json,
                    metadata_json=excluded.metadata_json
                """,
                (
                    node.article_id,
                    node.search_text,
                    json.dumps(list(vector)),
                    str(metadata.get("source") or ""),
                    metadata.get("published_at"),
                    json.dumps(metadata.get("entities") or [], ensure_ascii=False),
                    json.dumps(metadata, ensure_ascii=False),
                ),
            )

    def upsert_children(
        self, chunks: Sequence[ArticleChunk], vectors: Sequence[Sequence[float]]
    ) -> None:
        if len(chunks) != len(vectors):
            raise ValueError("chunks and vectors must have equal lengths")
        with self._connection() as connection:
            for chunk, vector in zip(chunks, vectors):
                metadata = chunk.metadata
                connection.execute(
                    """
                    INSERT INTO chunks (
                        chunk_id, article_id, chunk_index, text, start_offset,
                        end_offset, vector_json, source, published_at,
                        entities_json, metadata_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(chunk_id) DO UPDATE SET
                        article_id=excluded.article_id,
                        chunk_index=excluded.chunk_index,
                        text=excluded.text,
                        start_offset=excluded.start_offset,
                        end_offset=excluded.end_offset,
                        vector_json=excluded.vector_json,
                        source=excluded.source,
                        published_at=excluded.published_at,
                        entities_json=excluded.entities_json,
                        metadata_json=excluded.metadata_json
                    """,
                    (
                        chunk.id,
                        chunk.article_id,
                        chunk.index,
                        chunk.text,
                        chunk.start_offset,
                        chunk.end_offset,
                        json.dumps(list(vector)),
                        str(metadata.get("source") or ""),
                        metadata.get("published_at"),
                        json.dumps(metadata.get("entities") or [], ensure_ascii=False),
                        json.dumps(metadata, ensure_ascii=False),
                    ),
                )

    def search_parents(
        self,
        query_text: str,
        query_vector: Sequence[float],
        filters: SearchFilters,
        limit: int,
    ) -> list[ParentHit]:
        with self._connection() as connection:
            rows = connection.execute("SELECT * FROM parents").fetchall()
        documents = [self._parent_search_document(row) for row in rows]
        documents = [doc for doc in documents if self._matches_filters(doc, filters)]
        scores = _hybrid_scores(query_text, query_vector, documents)
        return [
            ParentHit(
                article_id=doc["article_id"],
                search_text=doc["text"],
                score=score["rrf"],
                dense_score=score["dense"],
                lexical_score=score["lexical"],
                metadata=doc["metadata"],
            )
            for doc, score in scores[:limit]
        ]

    def search_children(
        self,
        query_text: str,
        query_vector: Sequence[float],
        filters: SearchFilters,
        limit: int,
    ) -> list[ChunkHit]:
        with self._connection() as connection:
            rows = connection.execute("SELECT * FROM chunks").fetchall()
        documents = [self._chunk_search_document(row) for row in rows]
        documents = [doc for doc in documents if self._matches_filters(doc, filters)]
        scores = _hybrid_scores(query_text, query_vector, documents)
        return [
            ChunkHit(
                chunk_id=doc["chunk_id"],
                article_id=doc["article_id"],
                chunk_index=doc["chunk_index"],
                text=doc["text"],
                score=score["rrf"],
                dense_score=score["dense"],
                lexical_score=score["lexical"],
                metadata=doc["metadata"],
            )
            for doc, score in scores[:limit]
        ]

    def get_adjacent_chunks(
        self, article_id: str, chunk_index: int, radius: int = 1
    ) -> list[ArticleChunk]:
        start = max(0, chunk_index - radius)
        end = chunk_index + radius
        with self._connection() as connection:
            rows = connection.execute(
                """
                SELECT * FROM chunks
                WHERE article_id = ? AND chunk_index BETWEEN ? AND ?
                ORDER BY chunk_index
                """,
                (article_id, start, end),
            ).fetchall()
        return [self._row_to_chunk(row) for row in rows]

    def get_chunks(self, article_id: str, limit: int | None = None) -> list[ArticleChunk]:
        sql = "SELECT * FROM chunks WHERE article_id = ? ORDER BY chunk_index"
        params: tuple[Any, ...] = (article_id,)
        if limit is not None:
            sql += " LIMIT ?"
            params = (article_id, limit)
        with self._connection() as connection:
            rows = connection.execute(sql, params).fetchall()
        return [self._row_to_chunk(row) for row in rows]

    def count_articles(self) -> int:
        with self._connection() as connection:
            return int(connection.execute("SELECT COUNT(*) FROM articles").fetchone()[0])

    def count_chunks(self) -> int:
        with self._connection() as connection:
            return int(connection.execute("SELECT COUNT(*) FROM chunks").fetchone()[0])

    @staticmethod
    def _row_to_article(row: sqlite3.Row) -> Article:
        return Article(
            id=row["id"],
            title=row["title"],
            content=row["content"],
            lead=row["lead"],
            source=row["source"],
            published_at=_parse_datetime(row["published_at"]),
            url=row["url"],
            content_hash=row["content_hash"],
            updated_at=_parse_datetime(row["updated_at"]),
        )

    @staticmethod
    def _row_to_chunk(row: sqlite3.Row) -> ArticleChunk:
        return ArticleChunk(
            id=row["chunk_id"],
            article_id=row["article_id"],
            index=row["chunk_index"],
            text=row["text"],
            start_offset=row["start_offset"],
            end_offset=row["end_offset"],
            metadata=json.loads(row["metadata_json"]),
        )

    @staticmethod
    def _parent_search_document(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "article_id": row["article_id"],
            "text": row["search_text"],
            "vector": json.loads(row["vector_json"]),
            "source": row["source"],
            "published_at": row["published_at"],
            "entities": json.loads(row["entities_json"]),
            "metadata": json.loads(row["metadata_json"]),
        }

    @staticmethod
    def _chunk_search_document(row: sqlite3.Row) -> dict[str, Any]:
        metadata = json.loads(row["metadata_json"])
        return {
            "chunk_id": row["chunk_id"],
            "article_id": row["article_id"],
            "chunk_index": row["chunk_index"],
            "text": f"{metadata.get('title', '')}\n{row['text']}",
            "raw_text": row["text"],
            "vector": json.loads(row["vector_json"]),
            "source": row["source"],
            "published_at": row["published_at"],
            "entities": json.loads(row["entities_json"]),
            "metadata": metadata,
        }

    @staticmethod
    def _matches_filters(document: dict[str, Any], filters: SearchFilters) -> bool:
        if filters.sources and document.get("source") not in filters.sources:
            return False
        published = _parse_date(document.get("published_at"))
        if filters.start_date and (published is None or published < filters.start_date):
            return False
        if filters.end_date and (published is None or published > filters.end_date):
            return False
        if filters.entities:
            indexed = set(document.get("entities") or [])
            if not indexed.intersection(filters.entities):
                return False
        return True


def _hybrid_scores(
    query_text: str,
    query_vector: Sequence[float],
    documents: list[dict[str, Any]],
) -> list[tuple[dict[str, Any], dict[str, float]]]:
    if not documents:
        return []
    lexical_scores = _bm25_scores(query_text, [doc["text"] for doc in documents])
    dense_scores = [_cosine(query_vector, doc["vector"]) for doc in documents]
    lexical_rank = _positive_rank(lexical_scores)
    dense_rank = _positive_rank(dense_scores)
    combined: list[tuple[dict[str, Any], dict[str, float]]] = []
    for index, document in enumerate(documents):
        if index not in lexical_rank and index not in dense_rank:
            continue
        rrf = 0.0
        if index in lexical_rank:
            rrf += 1.0 / (60.0 + lexical_rank[index])
        if index in dense_rank:
            rrf += 1.0 / (60.0 + dense_rank[index])
        combined.append(
            (
                document,
                {
                    "rrf": rrf,
                    "lexical": lexical_scores[index],
                    "dense": dense_scores[index],
                },
            )
        )
    return sorted(combined, key=lambda item: item[1]["rrf"], reverse=True)


def _positive_rank(scores: Sequence[float]) -> dict[int, int]:
    ordered = [index for index in sorted(range(len(scores)), key=scores.__getitem__, reverse=True) if scores[index] > 0]
    return {index: rank for rank, index in enumerate(ordered, start=1)}


def _bm25_scores(query: str, documents: Sequence[str]) -> list[float]:
    query_tokens = tokenize(query)
    tokenized = [tokenize(document) for document in documents]
    if not query_tokens or not tokenized:
        return [0.0] * len(documents)
    average_length = sum(len(tokens) for tokens in tokenized) / max(1, len(tokenized))
    document_frequency: Counter[str] = Counter()
    for tokens in tokenized:
        document_frequency.update(set(tokens))
    scores: list[float] = []
    total_docs = len(tokenized)
    k1, b = 1.5, 0.75
    for tokens in tokenized:
        counts = Counter(tokens)
        length = len(tokens)
        score = 0.0
        for token in query_tokens:
            frequency = counts[token]
            if not frequency:
                continue
            doc_frequency = document_frequency[token]
            idf = math.log(1 + (total_docs - doc_frequency + 0.5) / (doc_frequency + 0.5))
            denominator = frequency + k1 * (
                1 - b + b * length / max(1.0, average_length)
            )
            score += idf * frequency * (k1 + 1) / denominator
        scores.append(score)
    return scores


def _cosine(left: Sequence[float], right: Sequence[float]) -> float:
    if not left or not right or len(left) != len(right):
        return 0.0
    return float(sum(a * b for a, b in zip(left, right)))


def _parse_datetime(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(value)
    except ValueError:
        return None


def _parse_date(value: str | None) -> date | None:
    parsed = _parse_datetime(value)
    if parsed:
        return parsed.date()
    if value:
        try:
            return date.fromisoformat(value[:10])
        except ValueError:
            return None
    return None

