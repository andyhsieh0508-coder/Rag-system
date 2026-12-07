from news_rag.application.retrieval import CandidateFusionPolicy
from news_rag.domain.models import ChunkHit, ParentHit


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

