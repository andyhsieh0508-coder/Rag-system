import json
import sqlite3
from datetime import datetime, timezone

from news_rag.application.ingestion import IndexingService
from news_rag.domain.models import Article
from news_rag.infrastructure.embeddings import HashingEmbeddingModel
from news_rag.infrastructure.sqlite_store import SQLiteStore


def test_embedding_version_change_rebuilds_existing_article(tmp_path):
    db_path = tmp_path / "index.db"
    store = SQLiteStore(db_path)
    store.upsert(
        Article(
            id="a1",
            title="台積電美國廠進度",
            content="台積電說明亞利桑那廠的新建置與量產進度。",
            updated_at=datetime(2026, 12, 8, tzinfo=timezone.utc),
        )
    )

    first = IndexingService(store, store, HashingEmbeddingModel(64))
    assert first.index_changed() == 1
    assert first.index_changed() == 0

    second = IndexingService(store, store, HashingEmbeddingModel(128))
    assert second.index_changed() == 1

    with sqlite3.connect(db_path) as connection:
        version = connection.execute(
            "SELECT embedding_version FROM index_manifest WHERE article_id='a1'"
        ).fetchone()[0]
        vector = json.loads(
            connection.execute(
                "SELECT vector_json FROM parents WHERE article_id='a1'"
            ).fetchone()[0]
        )
    assert version == "hashing-v1-128"
    assert len(vector) == 128
