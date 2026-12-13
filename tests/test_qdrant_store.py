from types import SimpleNamespace

import pytest

from news_rag.infrastructure.qdrant_store import QdrantSearchIndex


def test_qdrant_point_ids_are_deterministic_uuids():
    first = QdrantSearchIndex._point_id("child", "article-1:0:abc")
    second = QdrantSearchIndex._point_id("child", "article-1:0:abc")
    parent = QdrantSearchIndex._point_id("parent", "article-1:0:abc")

    assert first == second
    assert first != parent
    assert len(first) == 36


def test_qdrant_rrf_combines_dense_and_lexical_ranks():
    shared = SimpleNamespace(id="shared", score=0.7, payload={"article_id": "a"})
    dense_only = SimpleNamespace(id="dense", score=0.9, payload={"article_id": "b"})
    lexical_only = SimpleNamespace(id="lexical", score=8.0, payload={"article_id": "c"})

    results = QdrantSearchIndex._fuse_results(
        [dense_only, shared],
        [lexical_only, shared],
    )

    assert results[0]["payload"]["article_id"] == "a"
    assert results[0]["dense"] == 0.7
    assert results[0]["lexical"] == 0.7


def test_qdrant_rejects_wrong_vector_dimension():
    index = object.__new__(QdrantSearchIndex)
    index.vector_size = 1024

    with pytest.raises(ValueError, match="1024-dimensional"):
        index._validate_vector([0.0] * 384)
