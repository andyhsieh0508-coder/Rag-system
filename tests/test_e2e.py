from datetime import datetime, timezone
from pathlib import Path

from news_rag.bootstrap import AppContainer
from news_rag.config import Settings
from news_rag.domain.models import Article, EvidenceStatus, NO_RELEVANT_DATA_ANSWER


def build_container():
    return AppContainer.build(
        Settings(
            db_path=Path(":memory:"),
            embedding_dimension=128,
            min_evidence_score=0.01,
        )
    )


def add_articles(container):
    articles = [
        Article(
            id="tsmc-us",
            title="台積電擴大美國亞利桑那州投資",
            content=(
                "台積電表示，將持續擴大美國亞利桑那州的先進製程投資，"
                "並規劃新增晶圓廠與先進封裝設施。"
                "公司指出，相關建設將依客戶需求分階段推進。"
            ),
            source="測試新聞社",
            published_at=datetime(2026, 11, 28, tzinfo=timezone.utc),
            url="https://example.com/tsmc-us",
        ),
        Article(
            id="umc-sg",
            title="聯電公布新加坡擴產進度",
            content="聯電表示，新加坡新產能將按照客戶長期需求逐步開出。",
            source="測試新聞社",
            published_at=datetime(2026, 11, 18, tzinfo=timezone.utc),
            url="https://example.com/umc-sg",
        ),
    ]
    for article in articles:
        prepared = container.indexing.prepare_article(article)
        container.store.upsert(prepared)
    assert container.indexing.index_changed() == 2


def test_end_to_end_answer_has_grounded_citation():
    container = build_container()
    add_articles(container)

    result = container.ask_questions.ask("台積電在美國有什麼投資計畫？")

    assert result.evidence_status == EvidenceStatus.SUFFICIENT
    assert result.citations
    assert result.citations[0].article_id == "tsmc-us"
    assert "亞利桑那" in result.answer


def test_no_answer_does_not_invent_citation():
    container = build_container()
    add_articles(container)

    result = container.ask_questions.ask("火星幼稚園什麼時候開幕？")

    assert result.evidence_status == EvidenceStatus.INSUFFICIENT
    assert result.citations == []
    assert result.answer == NO_RELEVANT_DATA_ANSWER


def test_reindex_is_idempotent():
    container = build_container()
    add_articles(container)
    assert container.indexing.index_changed() == 0
    first_chunk_count = container.store.count_chunks()

    container.store.reset_index_status()
    assert container.indexing.index_changed() == 2
    assert container.store.count_chunks() == first_chunk_count

