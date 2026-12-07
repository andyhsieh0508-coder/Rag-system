# Architecture v0.1

## Runtime shape

The repository is a modular monolith with two process roles:

1. API/CLI process: validates a question, executes the QA graph and returns an answer.
2. Index process: imports changed articles, creates parent/child nodes and updates search indexes.

The local adapter uses SQLite for both canonical articles and the rebuildable search index. Production adapters are expected to map the same ports to MySQL and Qdrant after the actual MySQL schema and Qdrant deployment are available.

## Dependency direction

```text
interfaces -> application -> domain
                         ^
infrastructure ----------|
```

- `domain` contains data models and ports and imports no framework code.
- `application` contains ingestion, retrieval, QA policies and graph nodes.
- `infrastructure` implements storage, embedding, reranking and answer-model ports.
- `interfaces` exposes CLI and HTTP adapters.
- `bootstrap` is the only composition root allowed to instantiate concrete adapters.

## Ingestion transaction boundary

Indexing is idempotent rather than distributed-transactional:

1. Normalize and hash the article.
2. Persist canonical article.
3. Delete old derived nodes for the article.
4. Upsert parent and child nodes.
5. Mark `content_hash + embedding_version` as indexed.

Deterministic chunk IDs and upsert semantics make a failed job safe to retry.

## Retrieval stages

1. Analyze question into `QueryPlan` and hard metadata filters.
2. Search parent nodes and child nodes independently.
3. Each index combines BM25 and dense cosine rankings with RRF.
4. Map parent and child results to article IDs and fuse candidate articles.
5. Rerank `question + title + child` pairs.
6. Limit chunks per article and expand adjacent chunks.
7. Run Evidence Gate; rewrite once when evidence is insufficient.
8. Generate an answer and construct citations only from the evidence set.

## External adapter plan

| Port | Local implementation | Production target |
|---|---|---|
| `ArticleRepository` | `SQLiteStore` | MySQL read repository |
| `SearchIndex` | `SQLiteStore` | Qdrant parent/child collections |
| `EmbeddingModel` | `HashingEmbeddingModel` | `BAAI/bge-m3` |
| `Reranker` | `LexicalReranker` | `BAAI/bge-reranker-v2-m3` |
| `AnswerModel` | `ExtractiveAnswerModel` | Ollama/local Qwen |
| Graph runtime | `LocalQAGraph` | LangGraph `StateGraph` |

## Known MVP limits

- The dependency-free embedding and reranker validate software behavior, not final retrieval quality.
- The rule-based query analyzer supports basic entity aliases and simple date expressions.
- The local SQLite index performs linear scans and is intended for local validation only.
- HTTP binding can be restricted by the execution sandbox; CLI behavior is the reference local test path.

