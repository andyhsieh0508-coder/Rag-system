from datetime import datetime

from news_rag.application.ingestion import ArticleNormalizer, LeadExtractor, ParentChildChunker
from news_rag.domain.models import Article


def test_parent_child_chunker_preserves_parent_relationship():
    content = "。".join([f"這是第{i}段台積電新聞內容，包含投資與建廠資訊" for i in range(40)]) + "。"
    article = Article(
        id="a1",
        title="台積電投資新聞",
        content=content,
        source="測試社",
        published_at=datetime(2026, 12, 1),
    )
    normalized = ArticleNormalizer().normalize(article)
    lead = LeadExtractor(min_chars=30, max_chars=120).extract(normalized)
    result = ParentChildChunker(
        target_tokens=80, max_tokens=100, overlap_tokens=15, min_tokens=10
    ).split(normalized, lead, entities=("台積電",))

    assert result.parent.article_id == "a1"
    assert "台積電投資新聞" in result.parent.search_text
    assert len(result.children) > 1
    assert all(chunk.article_id == "a1" for chunk in result.children)
    assert [chunk.index for chunk in result.children] == list(range(len(result.children)))


def test_normalizer_removes_html_and_builds_hash():
    article = Article(id="a1", title="  標題 ", content="<p>第一段</p>\n<p>第二段</p>")
    normalized = ArticleNormalizer().normalize(article)
    assert normalized.title == "標題"
    assert "<p>" not in normalized.content
    assert len(normalized.content_hash) == 64

