from __future__ import annotations

from news_rag.application.ingestion import IndexingService
from news_rag.domain.models import SyncResult
from news_rag.domain.ports import (
    ArticleRepository,
    NewsSource,
    SyncStateRepository,
)


class NewsSyncService:
    def __init__(
        self,
        source: NewsSource,
        article_repository: ArticleRepository,
        sync_state: SyncStateRepository,
        indexing: IndexingService,
        source_name: str = "website_sqlite",
    ) -> None:
        self.source = source
        self.article_repository = article_repository
        self.sync_state = sync_state
        self.indexing = indexing
        self.source_name = source_name

    def sync(
        self,
        *,
        full: bool = False,
        build_index: bool = False,
        batch_size: int = 500,
    ) -> SyncResult:
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if full:
            self.sync_state.clear_sync_cursor(self.source_name)
            cursor = None
        else:
            cursor = self.sync_state.get_sync_cursor(self.source_name)
        synced = 0
        indexed = 0
        batches = 0
        while True:
            batch = self.source.list_articles(cursor=cursor, limit=batch_size)
            if not batch.articles:
                break
            for article in batch.articles:
                normalized = self.indexing.prepare_article(article)
                self.article_repository.upsert(normalized)
                synced += 1
            if build_index:
                indexed += self.indexing.index_changed(batch_size=batch_size)
            if batch.next_cursor:
                cursor = batch.next_cursor
                self.sync_state.save_sync_cursor(self.source_name, cursor)
            batches += 1
            if not batch.has_more:
                break
        return SyncResult(
            mode="full" if full else "incremental",
            synced_articles=synced,
            indexed_articles=indexed,
            batches=batches,
            cursor=cursor,
        )
