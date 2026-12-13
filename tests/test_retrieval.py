from news_rag.application.retrieval import CandidateFusionPolicy, RetrievalService
from news_rag.domain.models import (
    ChunkHit,
    ParentHit,
    RerankDocument,
    RerankResult,
)


def test_candidate_fusion_groups_parent_and_child_by_article():
    parents = [ParentHit(article_id="a", search_text="a", score=1.0)]
    children = [
        ChunkHit(
            chunk_id="a:0",
            article_id="a",
            chunk_index=0,
            text="a child",
            score=1.0,
        ),
        ChunkHit(
            chunk_id="b:0",
            article_id="b",
            chunk_index=0,
            text="b child",
            score=0.9,
        ),
    ]

    results = CandidateFusionPolicy().fuse(parents, children)

    assert results[0].article_id == "a"
    assert len(results[0].child_hits) == 1
    assert {item.article_id for item in results} == {"a", "b"}


def test_rerank_selection_keeps_at_most_ten_articles():
    retrieval = RetrievalService(None, None, None, None)
    results = [
        RerankResult(
            document=RerankDocument(
                id=f"a{index}:0",
                article_id=f"a{index}",
                text=f"content {index}",
                retrieval_score=1.0,
            ),
            score=1.0 - index / 100,
        )
        for index in range(12)
    ]

    selected = retrieval._select_reranked(results)

    assert len({item.document.article_id for item in selected}) == 10
    assert [item.document.article_id for item in selected] == [
        f"a{index}" for index in range(10)
    ]

