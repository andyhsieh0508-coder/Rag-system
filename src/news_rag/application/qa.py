from __future__ import annotations

import re
from calendar import monthrange
from datetime import date, datetime, timedelta

from news_rag.application.ingestion import DEFAULT_ENTITY_ALIASES
from news_rag.domain.models import (
    Citation,
    Evidence,
    EvidenceStatus,
    NO_RELEVANT_DATA_ANSWER,
    QueryPlan,
    QueryType,
    SearchFilters,
)
from news_rag.domain.ports import AnswerModel
from news_rag.text import normalize_for_search


class RuleBasedQueryAnalyzer:
    """Deterministic baseline; replaceable by a structured-output LLM analyzer."""

    def __init__(self, aliases: dict[str, tuple[str, ...]] | None = None) -> None:
        self.aliases = aliases or DEFAULT_ENTITY_ALIASES

    def analyze(self, question: str) -> QueryPlan:
        cleaned = question.strip()
        lowered = cleaned.lower()
        entities = tuple(
            canonical
            for canonical, aliases in self.aliases.items()
            if any(alias.lower() in lowered for alias in aliases)
        )
        query_type = self._classify(cleaned)
        start_date, end_date = self._time_range(cleaned)
        sort = "published_at_desc" if any(word in cleaned for word in ("最近", "最新")) else "relevance"
        return QueryPlan(
            original_question=cleaned,
            search_text=cleaned,
            query_type=query_type,
            filters=SearchFilters(
                start_date=start_date,
                end_date=end_date,
                entities=entities,
            ),
            entities=entities,
            events=(),
            sort=sort,
        )

    @staticmethod
    def _classify(question: str) -> QueryType:
        if any(term in question for term in ("整理", "摘要", "重點", "總結")):
            return QueryType.SUMMARY
        if any(term in question for term in ("找", "有哪些新聞", "相關新聞", "報導")):
            return QueryType.SEARCH
        return QueryType.FACT

    @staticmethod
    def _time_range(question: str) -> tuple[date | None, date | None]:
        today = date.today()
        year_month = re.search(
            r"(?P<year>(?:19|20)\d{2})\s*年?\s*(?P<month>1[0-2]|0?[1-9])\s*月",
            question,
        )
        if year_month:
            year = int(year_month.group("year"))
            month = int(year_month.group("month"))
            return (
                date(year, month, 1),
                date(year, month, monthrange(year, month)[1]),
            )
        year_only = re.search(r"(?P<year>(?:19|20)\d{2})\s*年", question)
        if year_only:
            year = int(year_only.group("year"))
            return date(year, 1, 1), date(year, 12, 31)
        if "今天" in question:
            return today, today
        if "上週" in question or "上周" in question:
            this_monday = today - timedelta(days=today.weekday())
            return this_monday - timedelta(days=7), this_monday - timedelta(days=1)
        match = re.search(r"最近\s*(\d+)\s*天", question)
        if match:
            days = max(1, min(3650, int(match.group(1))))
            return today - timedelta(days=days), today
        return None, None


class QueryRewriteService:
    def rewrite(self, plan: QueryPlan) -> QueryPlan:
        canonical = " ".join(plan.entities)
        rewritten = " ".join(part for part in (canonical, plan.original_question) if part)
        return QueryPlan(
            original_question=plan.original_question,
            search_text=rewritten,
            query_type=plan.query_type,
            filters=plan.filters,
            entities=plan.entities,
            events=plan.events,
            sort=plan.sort,
        )


class EvidenceGatePolicy:
    _cjk_sequence = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]+")
    _latin_term = re.compile(r"[a-z0-9][a-z0-9._-]{2,}")
    _stop_terms = {
        "什麼",
        "時候",
        "如何",
        "為何",
        "多少",
        "是否",
        "最新",
        "目前",
        "新聞",
        "請問",
        "可以",
        "有什",
    }
    _question_phrases = (
        "什麼時候",
        "有什麼",
        "是什麼",
        "為什麼",
        "怎麼樣",
        "請問",
        "目前",
        "最新",
        "是否",
        "可以",
        "如何",
        "多少",
    )

    def __init__(
        self,
        min_score: float = 0.05,
        require_lexical_grounding: bool = False,
    ) -> None:
        self.min_score = min_score
        self.require_lexical_grounding = require_lexical_grounding

    def evaluate(self, question: str, evidence: list[Evidence]) -> EvidenceStatus:
        if not evidence:
            return EvidenceStatus.INSUFFICIENT
        if max(item.score for item in evidence) < self.min_score:
            return EvidenceStatus.INSUFFICIENT
        if self.require_lexical_grounding and not self._is_lexically_grounded(
            question, evidence
        ):
            return EvidenceStatus.INSUFFICIENT
        return EvidenceStatus.SUFFICIENT

    def _is_lexically_grounded(
        self, question: str, evidence: list[Evidence]
    ) -> bool:
        query_terms = self._meaningful_terms(question)
        if not query_terms:
            return True
        evidence_text = "\n".join(item.text for item in evidence)
        evidence_terms = self._meaningful_terms(evidence_text)
        overlap = query_terms & evidence_terms
        if any(len(term) >= 3 for term in overlap):
            return True
        return len(overlap) >= 2 or (len(query_terms) == 1 and bool(overlap))

    @classmethod
    def _meaningful_terms(cls, text: str) -> set[str]:
        normalized = normalize_for_search(text)
        for phrase in cls._question_phrases:
            normalized = normalized.replace(phrase, " ")
        terms = set(cls._latin_term.findall(normalized))
        for sequence in cls._cjk_sequence.findall(normalized):
            for size in (4, 3, 2):
                terms.update(
                    sequence[index : index + size]
                    for index in range(len(sequence) - size + 1)
                )
        return {term for term in terms if term not in cls._stop_terms}


class AnswerGenerator:
    def __init__(
        self,
        model: AnswerModel,
        max_evidence_items: int = 10,
        max_article_chars: int = 1000,
    ) -> None:
        self.model = model
        self.max_evidence_items = max_evidence_items
        self.max_article_chars = max_article_chars

    def generate(self, question: str, evidence: list[Evidence]) -> str:
        blocks: list[str] = []
        for index, item in enumerate(evidence[: self.max_evidence_items], start=1):
            published = item.published_at.date().isoformat() if item.published_at else "日期不明"
            article_content = item.full_content.strip()
            if not article_content:
                article_content = "\n".join(chunk.text for chunk in item.chunks).strip()
            article_content = article_content[: self.max_article_chars]
            block = (
                f"[E{index}] article_id={item.article_id}\n"
                f"標題：{item.title}\n來源：{item.source}\n日期：{published}\n"
                f"全文：{article_content}"
            )
            blocks.append(block)
        return self.model.generate(question, "\n\n".join(blocks))


class CitationVerifier:
    _citation_pattern = re.compile(r"\[E(\d+)\]")

    @staticmethod
    def is_no_evidence_answer(answer: str) -> bool:
        return NO_RELEVANT_DATA_ANSWER in answer

    def build_and_verify(
        self, answer: str, evidence: list[Evidence]
    ) -> list[Citation]:
        cited_indexes = []
        for matched in self._citation_pattern.findall(answer):
            index = int(matched)
            if 1 <= index <= len(evidence) and index not in cited_indexes:
                cited_indexes.append(index)
        seen: set[str] = set()
        citations: list[Citation] = []
        for index in cited_indexes:
            item = evidence[index - 1]
            if item.article_id in seen:
                continue
            seen.add(item.article_id)
            citations.append(
                Citation(
                    article_id=item.article_id,
                    title=item.title,
                    source=item.source,
                    published_at=item.published_at,
                    url=item.url,
                )
            )
        return citations

