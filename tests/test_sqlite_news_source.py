import sqlite3
import uuid
from contextlib import closing
from pathlib import Path

from news_rag.bootstrap import AppContainer
from news_rag.config import Settings
from news_rag.infrastructure.sqlite_news_source import SQLiteNewsSource


def _source_path() -> Path:
    root = Path.cwd() / ".pytest-tmp"
    root.mkdir(parents=True, exist_ok=True)
    return root / f"news-source-{uuid.uuid4().hex}.db"


def _create_source(path: Path) -> None:
    with closing(sqlite3.connect(path)) as connection:
        connection.executescript(
            """
            CREATE TABLE news_articles (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                source TEXT NOT NULL,
                title TEXT NOT NULL,
                summary TEXT,
                content TEXT,
                url TEXT NOT NULL UNIQUE,
                published_at TEXT NOT NULL,
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
                updated_at DATETIME DEFAULT CURRENT_TIMESTAMP
            );
            """
        )
        connection.executemany(
            """
            INSERT INTO news_articles (
                id, source, title, summary, content, url,
                published_at, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    119119,
                    "ltn_business",
                    "台積電動土典禮 美媒爆川普擬合體黃仁勳",
                    "這個摘要不應被索引。",
                    "美國媒體披露台積電動土典禮的相關消息。",
                    "https://example.test/news/119119",
                    "2026-12-03T07:32:36+08:00",
                    "2026-12-03 00:00:58",
                    "2026-12-03 00:00:58",
                ),
                (
                    119120,
                    "ltn_business",
                    "只有摘要的新聞",
                    "這篇有摘要但沒有內文。",
                    None,
                    "https://example.test/news/119120",
                    "2026-12-03T08:00:00+08:00",
                    "2026-12-03 00:01:00",
                    "2026-12-03 00:01:00",
                ),
            ],
        )
        connection.commit()


def test_source_reads_only_title_and_content_from_actual_schema():
    path = _source_path()
    try:
        _create_source(path)
        source = SQLiteNewsSource(path)

        status = source.check()
        batch = source.list_articles(limit=10)

        assert status.article_count == 2
        assert status.indexable_count == 1
        assert len(batch.articles) == 1
        article = batch.articles[0]
        assert article.id == "119119"
        assert article.title.startswith("台積電動土典禮")
        assert article.content == "美國媒體披露台積電動土典禮的相關消息。"
        assert article.lead == ""
        assert article.source == ""
        assert article.url == ""
        assert article.published_at is None
    finally:
        path.unlink(missing_ok=True)


def test_full_and_incremental_sync_are_idempotent_and_leave_source_unchanged():
    path = _source_path()
    try:
        _create_source(path)
        container = AppContainer.build(
            Settings(
                db_path=Path(":memory:"),
                source_db_path=path,
                embedding_dimension=32,
            )
        )
        assert container.sync_news is not None

        first = container.sync_news.sync(full=True, build_index=True, batch_size=1)
        second = container.sync_news.sync(build_index=True, batch_size=1)

        assert first.synced_articles == 1
        assert first.indexed_articles == 1
        assert second.synced_articles == 0
        assert second.indexed_articles == 0
        assert container.store.count_articles() == 1
        assert container.store.count_chunks() >= 1

        with closing(sqlite3.connect(path)) as connection:
            connection.execute(
                """
                UPDATE news_articles
                SET content = ?, updated_at = ?
                WHERE id = ?
                """,
                (
                    "更新後的台積電新聞內文，應重新建立索引。",
                    "2026-12-04 00:00:00",
                    119119,
                ),
            )
            connection.commit()

        updated = container.sync_news.sync(build_index=True, batch_size=1)

        assert updated.synced_articles == 1
        assert updated.indexed_articles == 1
        assert "更新後" in container.store.get("119119").content
        with closing(sqlite3.connect(path)) as connection:
            tables = {
                row[0]
                for row in connection.execute(
                    "SELECT name FROM sqlite_master WHERE type = 'table'"
                )
            }
        assert "articles" not in tables
        assert "parents" not in tables
        assert "chunks" not in tables
        assert "index_manifest" not in tables
    finally:
        path.unlink(missing_ok=True)
