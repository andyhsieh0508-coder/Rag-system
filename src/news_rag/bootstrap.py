from __future__ import annotations

from dataclasses import dataclass

from news_rag.application.graph import (
    AskQuestionService,
    QANodes,
    build_qa_graph,
)
from news_rag.application.ingestion import IndexingService
from news_rag.application.qa import (
    AnswerGenerator,
    CitationVerifier,
    EvidenceGatePolicy,
    QueryRewriteService,
    RuleBasedQueryAnalyzer,
)
from news_rag.application.retrieval import RetrievalService
from news_rag.application.sync import NewsSyncService
from news_rag.config import Settings
from news_rag.domain.ports import SearchIndex
from news_rag.infrastructure.answer_models import (
    ExtractiveAnswerModel,
    IAIAnswerModel,
    OllamaAnswerModel,
)
from news_rag.infrastructure.embeddings import (
    CrossEncoderReranker,
    HashingEmbeddingModel,
    LexicalReranker,
    SentenceTransformerEmbeddingModel,
)
from news_rag.infrastructure.sqlite_store import SQLiteStore
from news_rag.infrastructure.sqlite_news_source import SQLiteNewsSource
from news_rag.infrastructure.qdrant_store import QdrantSearchIndex


@dataclass
class AppContainer:
    settings: Settings
    store: SQLiteStore
    search_index: SearchIndex
    indexing: IndexingService
    ask_questions: AskQuestionService
    graph: object
    news_source: SQLiteNewsSource | None = None
    sync_news: NewsSyncService | None = None

    @classmethod
    def build(cls, settings: Settings | None = None) -> "AppContainer":
        settings = settings or Settings.from_env()
        store = SQLiteStore(settings.db_path)
        if settings.embedding_backend == "sentence_transformer":
            embedder = SentenceTransformerEmbeddingModel(settings.embedding_model)
        else:
            embedder = HashingEmbeddingModel(settings.embedding_dimension)
        if settings.search_backend == "qdrant":
            search_index: SearchIndex = QdrantSearchIndex(
                url=settings.qdrant_url,
                api_key=settings.qdrant_api_key,
                timeout=settings.qdrant_timeout,
                vector_size=embedder.dimension,
                embedding_version=embedder.version,
                parent_collection=settings.qdrant_parent_collection,
                child_collection=settings.qdrant_child_collection,
            )
        else:
            search_index = store
        if settings.reranker_backend == "cross_encoder":
            reranker = CrossEncoderReranker(settings.reranker_model)
        else:
            reranker = LexicalReranker()
        if settings.answer_backend == "iai":
            answer_model = IAIAnswerModel(
                api_key=settings.iai_api_key or "",
                base_url=settings.iai_url,
                model=settings.iai_model,
                timeout_seconds=settings.iai_timeout,
                temperature=settings.iai_temperature,
                top_p=settings.iai_top_p,
                max_output_tokens=settings.iai_max_output_tokens,
            )
        elif settings.answer_backend == "ollama":
            answer_model = OllamaAnswerModel(
                base_url=settings.ollama_url,
                model=settings.ollama_model,
                temperature=settings.ollama_temperature,
                top_p=settings.ollama_top_p,
                top_k=settings.ollama_top_k,
                seed=settings.ollama_seed,
                max_output_tokens=settings.ollama_max_output_tokens,
            )
        else:
            answer_model = ExtractiveAnswerModel()
        indexing = IndexingService(
            article_repository=store,
            search_index=search_index,
            embedder=embedder,
        )
        retrieval = RetrievalService(
            article_repository=store,
            search_index=search_index,
            embedder=embedder,
            reranker=reranker,
        )
        nodes = QANodes(
            analyzer=RuleBasedQueryAnalyzer(),
            retrieval=retrieval,
            gate=EvidenceGatePolicy(
                settings.min_evidence_score,
                require_lexical_grounding=settings.reranker_backend == "lexical",
            ),
            rewriter=QueryRewriteService(),
            generator=AnswerGenerator(answer_model),
            citation_verifier=CitationVerifier(),
        )
        graph = build_qa_graph(nodes)
        news_source = (
            SQLiteNewsSource(settings.source_db_path)
            if settings.source_db_path
            else None
        )
        sync_news = (
            NewsSyncService(
                source=news_source,
                article_repository=store,
                sync_state=store,
                indexing=indexing,
            )
            if news_source
            else None
        )
        return cls(
            settings=settings,
            store=store,
            search_index=search_index,
            indexing=indexing,
            ask_questions=AskQuestionService(graph),
            graph=graph,
            news_source=news_source,
            sync_news=sync_news,
        )


def build_news_source(settings: Settings) -> SQLiteNewsSource:
    if settings.source_db_path is None:
        raise ValueError(
            "NEWS_SOURCE_SQLITE_PATH is not configured; set it to the website app.db"
        )
    return SQLiteNewsSource(settings.source_db_path)

