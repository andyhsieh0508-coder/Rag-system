from __future__ import annotations

from collections import defaultdict
from typing import Sequence

from news_rag.domain.models import (
    ArticleCandidate,
    ArticleChunk,
    ChunkHit,
    Evidence,
    ParentHit,
    QueryPlan,
    RerankDocument,
    RetrievalResult,
)
from news_rag.domain.ports import ArticleRepository, EmbeddingModel, Reranker, SearchIndex


class CandidateFusionPolicy:
    def __init__(self, rrf_k: int = 60) -> None:
        self.rrf_k = rrf_k

    def fuse(
        self, parent_hits: Sequence[ParentHit], child_hits: Sequence[ChunkHit]
    ) -> list[ArticleCandidate]:
        by_article: dict[str, ArticleCandidate] = {}
        for rank, hit in enumerate(parent_hits, start=1):
            candidate = by_article.setdefault(
                hit.article_id,
                ArticleCandidate(article_id=hit.article_id, fused_score=0.0),
            )
            candidate.parent_hit = hit
            candidate.fused_score += 1.0 / (self.rrf_k + rank)
        best_child_rank: dict[str, int] = {}
        for rank, hit in enumerate(child_hits, start=1):
            candidate = by_article.setdefault(
                hit.article_id,
                ArticleCandidate(article_id=hit.article_id, fused_score=0.0),
            )
            candidate.child_hits.append(hit)
            best_child_rank.setdefault(hit.article_id, rank)
        for article_id, rank in best_child_rank.items():
            by_article[article_id].fused_score += 1.0 / (self.rrf_k + rank)
        return sorted(by_article.values(), key=lambda item: item.fused_score, reverse=True)


class RetrievalService:
    def __init__(
        self,
        article_repository: ArticleRepository,
        search_index: SearchIndex,
        embedder: EmbeddingModel,
        reranker: Reranker,
        fusion: CandidateFusionPolicy | None = None,
        parent_limit: int = 20,
        child_limit: int = 50,
        candidate_article_limit: int = 20,
        rerank_limit: int = 40,
        final_chunk_limit: int = 20,
        final_article_limit: int = 10,
        max_chunks_per_article: int = 2,
        context_radius: int = 1,
    ) -> None:
        self.article_repository = article_repository
        self.search_index = search_index
        self.embedder = embedder
        self.reranker = reranker
        self.fusion = fusion or CandidateFusionPolicy()
        self.parent_limit = parent_limit
        self.child_limit = child_limit
        self.candidate_article_limit = candidate_article_limit
        self.rerank_limit = rerank_limit
        self.final_chunk_limit = final_chunk_limit
        self.final_article_limit = final_article_limit
        self.max_chunks_per_article = max_chunks_per_article
        self.context_radius = context_radius

    def retrieve(self, plan: QueryPlan) -> RetrievalResult:
        query_vector = self.embedder.embed_query(plan.search_text)
        parent_hits = self.search_index.search_parents(
            plan.search_text, query_vector, plan.filters, self.parent_limit
        )
        child_hits = self.search_index.search_children(
            plan.search_text, query_vector, plan.filters, self.child_limit
        )
        candidates = self.fusion.fuse(parent_hits, child_hits)[
            : self.candidate_article_limit
        ]
        allowed_articles = {candidate.article_id for candidate in candidates}
        rerank_documents: list[RerankDocument] = []
        child_by_id: dict[str, ChunkHit] = {}
        for hit in child_hits:
            if hit.article_id not in allowed_articles:
                continue
            child_by_id[hit.chunk_id] = hit
            rerank_documents.append(
                RerankDocument(
                    id=hit.chunk_id,
                    article_id=hit.article_id,
                    chunk_index=hit.chunk_index,
                    text=hit.text,
                    retrieval_score=hit.score,
                )
            )
            if len(rerank_documents) >= self.rerank_limit:
                break
        reranked = self.reranker.rerank(plan.original_question, rerank_documents)
        selected = self._select_reranked(reranked)
        evidence = self._build_evidence(selected, candidates)
        return RetrievalResult(
            candidates=candidates,
            evidence=evidence,
            parent_hit_count=len(parent_hits),
            child_hit_count=len(child_hits),
        )

    def _select_reranked(self, results):
        selected = []
        counts: defaultdict[str, int] = defaultdict(int)
        selected_articles: set[str] = set()
        for result in results:
            article_id = result.document.article_id
            if counts[article_id] >= self.max_chunks_per_article:
                continue
            if (
                article_id not in selected_articles
                and len(selected_articles) >= self.final_article_limit
            ):
                continue
            selected.append(result)
            counts[article_id] += 1
            selected_articles.add(article_id)
            if len(selected) >= self.final_chunk_limit:
                break
        return selected

    def _build_evidence(self, reranked, candidates: list[ArticleCandidate]) -> list[Evidence]:
        matched: defaultdict[str, list] = defaultdict(list)
        scores: dict[str, float] = {}
        for result in reranked:
            matched[result.document.article_id].append(result.document)
            scores[result.document.article_id] = max(
                scores.get(result.document.article_id, float("-inf")), result.score
            )
        # Fill article-level context up to the requested limit with fused
        # parent/child candidates. Reranked articles retain their rerank score;
        # fallback candidates use their fused retrieval score.
        for candidate in candidates:
            if len(matched) >= self.final_article_limit:
                break
            if candidate.article_id in matched:
                continue
            chunks = self.search_index.get_chunks(candidate.article_id, limit=1)
            if not chunks:
                continue
            chunk = chunks[0]
            matched[candidate.article_id] = [
                RerankDocument(
                    id=chunk.id,
                    article_id=chunk.article_id,
                    chunk_index=chunk.index,
                    text=chunk.text,
                    retrieval_score=candidate.fused_score,
                )
            ]
            scores[candidate.article_id] = candidate.fused_score
        articles = {
            article.id: article
            for article in self.article_repository.get_many(list(matched.keys()))
        }
        evidence: list[Evidence] = []
        for article_id, documents in matched.items():
            article = articles.get(article_id)
            if not article:
                continue
            expanded: dict[int, ArticleChunk] = {}
            for document in documents:
                for chunk in self.search_index.get_adjacent_chunks(
                    article_id, document.chunk_index, self.context_radius
                ):
                    expanded[chunk.index] = chunk
            evidence.append(
                Evidence(
                    article_id=article_id,
                    title=article.title,
                    source=article.source,
                    published_at=article.published_at,
                    url=article.url,
                    chunks=[expanded[index] for index in sorted(expanded)],
                    score=scores.get(article_id, 0.0),
                    full_content=article.content,
                )
            )
        return sorted(evidence, key=lambda item: item.score, reverse=True)

