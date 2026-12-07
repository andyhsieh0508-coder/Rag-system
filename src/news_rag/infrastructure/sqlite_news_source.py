from __future__ import annotations

import sqlite3
from contextlib import closing
from datetime import datetime
from pathlib import Path

from news_rag.domain.models import (
    Article,
    SourceBatch,
    SourceStatus,
    SyncCursor,
)


class SQLiteNewsSource:
    """Read-only adapter for the website's news_articles table."""

    REQUIRED_COLUMNS = {"id", "title", "content", "updated_at"}

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path).expanduser().resolve()

    def _connect(self) -> sqlite3.Connection:
        if not self.path.is_file():
            raise FileNotFoundError(f"source database does not exist: {self.path}")
        connection = sqlite3.connect(f"{self.path.as_uri()}?mode=ro", uri=True)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA query_only = ON")
        connection.execute("PRAGMA busy_timeout = 5000")
        return connection

    def check(self) -> SourceStatus:
        with closing(self._connect()) as connection:
            self._validate_schema(connection)
            counts = connection.execute(
                """
                SELECT
                    COUNT(*) AS article_count,
                    SUM(CASE WHEN TRIM(COALESCE(title, '')) != ''
                                  AND TRIM(COALESCE(content, '')) != ''
                             THEN 1 ELSE 0 END) AS indexable_count
                FROM news_articles
                """
            ).fetchone()
            latest = connection.execute(
                """
                SELECT id, updated_at
                FROM news_articles
                ORDER BY COALESCE(updated_at, '') DESC, id DESC
                LIMIT 1
                """
            ).fetchone()
        return SourceStatus(
            path=str(self.path),
            article_count=int(counts["article_count"] or 0),
            indexable_count=int(counts["indexable_count"] or 0),
            latest_article_id=int(latest["id"]) if latest else None,
            latest_updated_at=str(latest["updated_at"] or "") if latest else None,
        )

    def list_articles(
        self, cursor: SyncCursor | None = None, limit: int = 500
    ) -> SourceBatch:
        if limit <= 0:
            raise ValueError("limit must be positive")
        where = (
            "TRIM(COALESCE(title, '')) != ''"
            " AND TRIM(COALESCE(content, '')) != ''"
        )
        params: list[object] = []
        if cursor:
            where += (
                " AND (COALESCE(updated_at, '') > ?"
                " OR (COALESCE(updated_at, '') = ? AND id > ?))"
            )
            params.extend(
                [cursor.updated_at, cursor.updated_at, cursor.article_id]
            )
        params.append(limit + 1)
        with closing(self._connect()) as connection:
            self._validate_schema(connection)
            rows = connection.execute(
                f"""
                SELECT id, title, content, updated_at
                FROM news_articles
                WHERE {where}
                ORDER BY COALESCE(updated_at, ''), id
                LIMIT ?
                """,
                tuple(params),
            ).fetchall()
        has_more = len(rows) > limit
        selected = rows[:limit]
        articles = tuple(self._row_to_article(row) for row in selected)
        next_cursor = None
        if selected:
            last = selected[-1]
            next_cursor = SyncCursor(
                updated_at=str(last["updated_at"] or ""),
                article_id=int(last["id"]),
            )
        return SourceBatch(
            articles=articles,
            next_cursor=next_cursor,
            has_more=has_more,
        )

    def _validate_schema(self, connection: sqlite3.Connection) -> None:
        exists = connection.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
            ("news_articles",),
        ).fetchone()
        if not exists:
            raise ValueError("source database is missing table: news_articles")
        columns = {
            row["name"]
            for row in connection.execute("PRAGMA table_info(news_articles)")
        }
        missing = sorted(self.REQUIRED_COLUMNS - columns)
        if missing:
            raise ValueError(
                "news_articles is missing required column(s): " + ", ".join(missing)
            )

    @staticmethod
    def _row_to_article(row: sqlite3.Row) -> Article:
        return Article(
            id=str(row["id"]),
            title=str(row["title"] or "").strip(),
            content=str(row["content"] or "").strip(),
            updated_at=_parse_datetime(row["updated_at"]),
        )


def _parse_datetime(value: object | None) -> datetime | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        return datetime.fromisoformat(text)
    except ValueError as exc:
        raise ValueError(f"invalid source updated_at: {value}") from exc
