from __future__ import annotations

import hashlib
import math
from typing import Sequence

from news_rag.domain.models import ModelUnavailableError, RerankDocument, RerankResult
from news_rag.text import tokenize


class HashingEmbeddingModel:
    """Deterministic local embedding used for dependency-free development.

    This is not a replacement for BGE-M3. It preserves the production interface
    and makes indexing, vector search, graph routing and tests executable offline.
    """

    def __init__(self, dimension: int = 384) -> None:
        if dimension < 32:
            raise ValueError("embedding dimension must be at least 32")
        self.dimension = dimension

    @property
    def version(self) -> str:
        return f"hashing-v1-{self.dimension}"

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)

    def _embed(self, text: str) -> list[float]:
        vector = [0.0] * self.dimension
        for token in tokenize(text):
            digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
            value = int.from_bytes(digest, "little")
            index = value % self.dimension
            sign = 1.0 if (value >> 8) & 1 else -1.0
            vector[index] += sign
        norm = math.sqrt(sum(value * value for value in vector))
        if norm:
            vector = [value / norm for value in vector]
        return vector


class SentenceTransformerEmbeddingModel:
    def __init__(self, model_name: str) -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise ModelUnavailableError(
                "sentence-transformers is not installed; install the 'models' extra"
            ) from exc
        self.model_name = model_name
        self.model = SentenceTransformer(model_name)
        dimension = self.model.get_sentence_embedding_dimension()
        if not dimension:
            raise ModelUnavailableError(
                f"embedding model {model_name!r} did not report its vector dimension"
            )
        self.dimension = int(dimension)

    @property
    def version(self) -> str:
        return f"sentence-transformers:{self.model_name}:normalized-v1"

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        vectors = self.model.encode(
            list(texts), normalize_embeddings=True, show_progress_bar=False
        )
        return [vector.tolist() for vector in vectors]

    def embed_query(self, text: str) -> list[float]:
        vector = self.model.encode(
            text, normalize_embeddings=True, show_progress_bar=False
        )
        return vector.tolist()


class LexicalReranker:
    """Local reranker that mirrors a Cross-Encoder's query-document contract."""

    def rerank(
        self, query: str, documents: Sequence[RerankDocument]
    ) -> list[RerankResult]:
        # Single CJK characters create many accidental overlaps (for example
        # 時 in unrelated queries). Prefer multi-character terms for the local
        # reranker; the production Cross-Encoder does not need this heuristic.
        query_tokens = {token for token in tokenize(query) if len(token) > 1}
        results: list[RerankResult] = []
        for document in documents:
            document_tokens = {
                token for token in tokenize(document.text) if len(token) > 1
            }
            overlap = len(query_tokens & document_tokens)
            lexical = overlap / max(1, len(query_tokens))
            score = 0.75 * lexical + 0.25 * max(0.0, document.retrieval_score)
            results.append(RerankResult(document=document, score=score))
        return sorted(results, key=lambda item: item.score, reverse=True)


class CrossEncoderReranker:
    def __init__(self, model_name: str) -> None:
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as exc:
            raise ModelUnavailableError(
                "sentence-transformers is not installed; install the 'models' extra"
            ) from exc
        self.model_name = model_name
        self.model = CrossEncoder(model_name)

    def rerank(
        self, query: str, documents: Sequence[RerankDocument]
    ) -> list[RerankResult]:
        if not documents:
            return []
        pairs = [(query, document.text) for document in documents]
        scores = self.model.predict(pairs)
        results = [
            RerankResult(document=document, score=float(score))
            for document, score in zip(documents, scores)
        ]
        return sorted(results, key=lambda item: item.score, reverse=True)

