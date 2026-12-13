from __future__ import annotations

import hashlib
import html
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Iterable

from news_rag.domain.models import Article, ArticleChunk, ParentNode
from news_rag.domain.ports import ArticleRepository, EmbeddingModel, SearchIndex
from news_rag.text import estimate_tokens, split_sentences


DEFAULT_ENTITY_ALIASES: dict[str, tuple[str, ...]] = {
    "台積電": ("台積電", "台積公司", "tsmc", "2330"),
    "聯電": ("聯電", "umc", "2303"),
    "聯發科": ("聯發科", "mediatek", "2454"),
    "鴻海": ("鴻海", "富士康", "foxconn", "2317"),
    "世界先進": ("世界先進", "vis", "5347"),
}


@dataclass(frozen=True)
class ChunkingResult:
    article: Article
    parent: ParentNode
    children: list[ArticleChunk]


class ArticleNormalizer:
    _tag_re = re.compile(r"<[^>]+>")
    _space_re = re.compile(r"[ \t\f\v]+")
    _blank_re = re.compile(r"\n{3,}")

    def normalize(self, article: Article) -> Article:
        content = html.unescape(article.content or "")
        content = self._tag_re.sub(" ", content)
        content = content.replace("\r\n", "\n").replace("\r", "\n")
        lines = []
        for raw_line in content.split("\n"):
            line = self._space_re.sub(" ", raw_line).strip()
            if line:
                lines.append(line)
        content = self._blank_re.sub("\n\n", "\n".join(lines)).strip()
        title = self._space_re.sub(" ", html.unescape(article.title or "")).strip()
        digest = hashlib.sha256(f"{title}\n{content}".encode("utf-8")).hexdigest()
        return Article(
            id=str(article.id).strip(),
            title=title,
            content=content,
            source=(article.source or "").strip(),
            published_at=article.published_at,
            url=(article.url or "").strip(),
            lead=article.lead,
            content_hash=digest,
            updated_at=article.updated_at or datetime.now(timezone.utc),
        )


class LeadExtractor:
    _noise_patterns = (
        re.compile(r"^[（(]?中央社(?:記者)?"),
        re.compile(r"^記者.{0,20}(?:報導|電)$"),
        re.compile(r"^(?:圖|圖片|照片)[：:]"),
        re.compile(r"^更新時間[：:]"),
    )

    def __init__(self, min_chars: int = 100, max_chars: int = 300) -> None:
        self.min_chars = min_chars
        self.max_chars = max_chars

    def extract(self, article: Article) -> str:
        if article.lead and article.lead.strip():
            return article.lead.strip()[: self.max_chars]
        paragraphs = [part.strip() for part in article.content.split("\n") if part.strip()]
        selected: list[str] = []
        length = 0
        for paragraph in paragraphs:
            if any(pattern.search(paragraph) for pattern in self._noise_patterns):
                continue
            selected.append(paragraph)
            length += len(paragraph)
            if length >= self.min_chars:
                break
        return "".join(selected)[: self.max_chars]


class ParentChildChunker:
    def __init__(
        self,
        target_tokens: int = 380,
        max_tokens: int = 450,
        overlap_tokens: int = 60,
        min_tokens: int = 30,
    ) -> None:
        if not (0 <= overlap_tokens < target_tokens <= max_tokens):
            raise ValueError("chunk token settings are inconsistent")
        self.target_tokens = target_tokens
        self.max_tokens = max_tokens
        self.overlap_tokens = overlap_tokens
        self.min_tokens = min_tokens

    def split(
        self, article: Article, lead: str, entities: Iterable[str] = ()
    ) -> ChunkingResult:
        metadata = {
            "title": article.title,
            "source": article.source,
            "published_at": article.published_at.isoformat()
            if article.published_at
            else None,
            "url": article.url,
            "entities": sorted(set(entities)),
        }
        parent = ParentNode(
            article_id=article.id,
            search_text=f"標題：{article.title}\n導言：{lead}".strip(),
            metadata=metadata,
        )
        sentences = split_sentences(article.content)
        if not sentences and article.content:
            sentences = [article.content]
        bodies = self._pack_sentences(sentences)
        children: list[ArticleChunk] = []
        search_from = 0
        for index, body in enumerate(bodies):
            start = article.content.find(body, search_from)
            if start < 0:
                start = max(0, search_from)
            end = start + len(body)
            search_from = max(start + 1, end - 1)
            chunk_hash = hashlib.sha1(body.encode("utf-8")).hexdigest()[:10]
            children.append(
                ArticleChunk(
                    id=f"{article.id}:{index}:{chunk_hash}",
                    article_id=article.id,
                    index=index,
                    text=body,
                    start_offset=start,
                    end_offset=end,
                    metadata=metadata,
                )
            )
        normalized = Article(**{**article.__dict__, "lead": lead})
        return ChunkingResult(article=normalized, parent=parent, children=children)

    def _pack_sentences(self, sentences: list[str]) -> list[str]:
        if not sentences:
            return []
        chunks: list[str] = []
        current: list[str] = []
        current_tokens = 0
        for sentence in sentences:
            sentence_tokens = estimate_tokens(sentence)
            if sentence_tokens > self.max_tokens:
                pieces = self._split_oversized(sentence)
            else:
                pieces = [sentence]
            for piece in pieces:
                piece_tokens = estimate_tokens(piece)
                would_overflow = current and current_tokens + piece_tokens > self.max_tokens
                if would_overflow or (
                    current and current_tokens >= self.target_tokens
                ):
                    chunks.append("".join(current))
                    current = self._overlap_tail(current)
                    current_tokens = sum(estimate_tokens(item) for item in current)
                current.append(piece)
                current_tokens += piece_tokens
        if current:
            body = "".join(current)
            if chunks and estimate_tokens(body) < self.min_tokens:
                chunks[-1] += body
            else:
                chunks.append(body)
        return chunks

    def _overlap_tail(self, sentences: list[str]) -> list[str]:
        tail: list[str] = []
        total = 0
        for sentence in reversed(sentences):
            tokens = estimate_tokens(sentence)
            if tail and total + tokens > self.overlap_tokens:
                break
            tail.insert(0, sentence)
            total += tokens
            if total >= self.overlap_tokens:
                break
        return tail

    def _split_oversized(self, sentence: str) -> list[str]:
        approx_chars = max(80, self.max_tokens)
        return [
            sentence[index : index + approx_chars]
            for index in range(0, len(sentence), approx_chars)
        ]


class EntityExtractor:
    def __init__(self, aliases: dict[str, tuple[str, ...]] | None = None) -> None:
        self.aliases = aliases or DEFAULT_ENTITY_ALIASES

    def extract(self, text: str) -> tuple[str, ...]:
        lowered = text.lower()
        return tuple(
            canonical
            for canonical, aliases in self.aliases.items()
            if any(alias.lower() in lowered for alias in aliases)
        )


class IndexingService:
    def __init__(
        self,
        article_repository: ArticleRepository,
        search_index: SearchIndex,
        embedder: EmbeddingModel,
        normalizer: ArticleNormalizer | None = None,
        lead_extractor: LeadExtractor | None = None,
        chunker: ParentChildChunker | None = None,
        entity_extractor: EntityExtractor | None = None,
    ) -> None:
        self.article_repository = article_repository
        self.search_index = search_index
        self.embedder = embedder
        self.normalizer = normalizer or ArticleNormalizer()
        self.lead_extractor = lead_extractor or LeadExtractor()
        self.chunker = chunker or ParentChildChunker()
        self.entity_extractor = entity_extractor or EntityExtractor()

    def prepare_article(self, article: Article) -> Article:
        normalized = self.normalizer.normalize(article)
        normalized.lead = self.lead_extractor.extract(normalized)
        return normalized

    def index_article(self, article: Article) -> ChunkingResult:
        normalized = self.prepare_article(article)
        entities = self.entity_extractor.extract(
            f"{normalized.title}\n{normalized.content}"
        )
        result = self.chunker.split(normalized, normalized.lead, entities)
        parent_vector = self.embedder.embed_documents([result.parent.search_text])[0]
        child_texts = [
            f"標題：{normalized.title}\n內文：{chunk.text}"
            for chunk in result.children
        ]
        child_vectors = self.embedder.embed_documents(child_texts) if child_texts else []
        # Persist the canonical article before derived nodes so stores with
        # foreign-key constraints remain consistent.
        self.article_repository.upsert(result.article)
        self.search_index.delete_article(normalized.id)
        self.search_index.upsert_parent(result.parent, parent_vector)
        self.search_index.upsert_children(result.children, child_vectors)
        self.article_repository.mark_indexed(
            normalized.id, normalized.content_hash, self.embedder.version
        )
        return result

    def _index_batch(self, articles: list[Article]) -> int:
        """Embed one database batch in two model calls instead of per article."""
        if not articles:
            return 0

        results: list[ChunkingResult] = []
        for article in articles:
            normalized = self.prepare_article(article)
            entities = self.entity_extractor.extract(
                f"{normalized.title}\n{normalized.content}"
            )
            results.append(
                self.chunker.split(normalized, normalized.lead, entities)
            )

        parent_vectors = self.embedder.embed_documents(
            [result.parent.search_text for result in results]
        )
        child_counts = [len(result.children) for result in results]
        child_texts = [
            f"標題：{result.article.title}\n內容：{chunk.text}"
            for result in results
            for chunk in result.children
        ]
        child_vectors = (
            self.embedder.embed_documents(child_texts) if child_texts else []
        )

        child_offset = 0
        for result, parent_vector, child_count in zip(
            results, parent_vectors, child_counts
        ):
            next_offset = child_offset + child_count
            # Persist the canonical article before derived nodes so stores with
            # foreign-key constraints remain consistent.
            self.article_repository.upsert(result.article)
            self.search_index.delete_article(result.article.id)
            self.search_index.upsert_parent(result.parent, parent_vector)
            self.search_index.upsert_children(
                result.children,
                child_vectors[child_offset:next_offset],
            )
            self.article_repository.mark_indexed(
                result.article.id,
                result.article.content_hash,
                self.embedder.version,
            )
            child_offset = next_offset
        return len(results)

    def index_changed(self, batch_size: int = 100) -> int:
        indexed = 0
        while True:
            articles = self.article_repository.list_changed(
                limit=batch_size,
                embedding_version=self.embedder.version,
            )
            if not articles:
                break
            indexed += self._index_batch(articles)
            if len(articles) < batch_size:
                break
        return indexed

