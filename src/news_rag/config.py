from __future__ import annotations

import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class Settings:
    db_path: Path
    source_db_path: Path | None = None
    home_dir: Path = Path(".")
    search_backend: str = "sqlite"
    qdrant_url: str = "http://127.0.0.1:6333"
    qdrant_api_key: str | None = None
    qdrant_parent_collection: str = "news_parents_bge_m3_v1"
    qdrant_child_collection: str = "news_children_bge_m3_v1"
    qdrant_timeout: float = 10.0
    embedding_backend: str = "hashing"
    embedding_model: str = "BAAI/bge-m3"
    embedding_dimension: int = 384
    reranker_backend: str = "lexical"
    reranker_model: str = "BAAI/bge-reranker-v2-m3"
    answer_backend: str = "extractive"
    iai_url: str = "https://www.iai.nkust.edu.tw/aihub"
    iai_api_key: str | None = None
    iai_model: str = "Furen-std"
    iai_timeout: float = 180.0
    iai_temperature: float = 0.0
    iai_top_p: float = 0.5
    iai_max_output_tokens: int = 512
    ollama_url: str = "http://127.0.0.1:11434"
    ollama_model: str = "qwen3:1.7b"
    ollama_temperature: float = 0.0
    ollama_top_p: float = 0.5
    ollama_top_k: int = 10
    ollama_seed: int = 42
    ollama_max_output_tokens: int = 512
    min_evidence_score: float = 0.05
    api_host: str = "127.0.0.1"
    api_port: int = 8080
    source_sync_batch_size: int = 500

    @classmethod
    def from_env(cls, env_file: str | Path | None = None) -> "Settings":
        loaded_env = _load_env_file(env_file)
        default_home = loaded_env.parent if loaded_env else Path.cwd()
        home_dir = Path(os.getenv("NEWS_RAG_HOME", str(default_home))).expanduser()
        if not home_dir.is_absolute():
            home_dir = (default_home / home_dir).resolve()
        else:
            home_dir = home_dir.resolve()
        db_path = _resolve_runtime_path(
            os.getenv("NEWS_RAG_INDEX_DB_PATH")
            or os.getenv("NEWS_RAG_DB_PATH", "data/news_rag.db"),
            home_dir,
        )
        source_path_value = os.getenv("NEWS_SOURCE_SQLITE_PATH", "").strip()
        source_db_path = (
            _resolve_runtime_path(source_path_value, home_dir)
            if source_path_value
            else None
        )
        settings = cls(
            db_path=db_path,
            source_db_path=source_db_path,
            home_dir=home_dir,
            search_backend=os.getenv("NEWS_RAG_SEARCH_BACKEND", "sqlite"),
            qdrant_url=os.getenv(
                "NEWS_RAG_QDRANT_URL", "http://127.0.0.1:6333"
            ),
            qdrant_api_key=os.getenv("NEWS_RAG_QDRANT_API_KEY") or None,
            qdrant_parent_collection=os.getenv(
                "NEWS_RAG_QDRANT_PARENT_COLLECTION", "news_parents_bge_m3_v1"
            ),
            qdrant_child_collection=os.getenv(
                "NEWS_RAG_QDRANT_CHILD_COLLECTION", "news_children_bge_m3_v1"
            ),
            qdrant_timeout=float(os.getenv("NEWS_RAG_QDRANT_TIMEOUT", "10.0")),
            embedding_backend=os.getenv("NEWS_RAG_EMBEDDING_BACKEND", "hashing"),
            embedding_model=os.getenv("NEWS_RAG_EMBEDDING_MODEL", "BAAI/bge-m3"),
            embedding_dimension=int(os.getenv("NEWS_RAG_EMBEDDING_DIMENSION", "384")),
            reranker_backend=os.getenv("NEWS_RAG_RERANKER_BACKEND", "lexical"),
            reranker_model=os.getenv(
                "NEWS_RAG_RERANKER_MODEL", "BAAI/bge-reranker-v2-m3"
            ),
            answer_backend=os.getenv("NEWS_RAG_ANSWER_BACKEND", "extractive"),
            iai_url=os.getenv(
                "NEWS_RAG_IAI_URL", "https://www.iai.nkust.edu.tw/aihub"
            ),
            iai_api_key=os.getenv("NEWS_RAG_IAI_API_KEY") or None,
            iai_model=os.getenv("NEWS_RAG_IAI_MODEL", "Furen-std"),
            iai_timeout=float(os.getenv("NEWS_RAG_IAI_TIMEOUT", "180.0")),
            iai_temperature=float(
                os.getenv("NEWS_RAG_IAI_TEMPERATURE", "0.0")
            ),
            iai_top_p=float(os.getenv("NEWS_RAG_IAI_TOP_P", "0.5")),
            iai_max_output_tokens=int(
                os.getenv("NEWS_RAG_IAI_MAX_OUTPUT_TOKENS", "512")
            ),
            ollama_url=os.getenv(
                "NEWS_RAG_OLLAMA_URL", "http://127.0.0.1:11434"
            ),
            ollama_model=os.getenv("NEWS_RAG_OLLAMA_MODEL", "qwen3:1.7b"),
            ollama_temperature=float(
                os.getenv("NEWS_RAG_OLLAMA_TEMPERATURE", "0.0")
            ),
            ollama_top_p=float(os.getenv("NEWS_RAG_OLLAMA_TOP_P", "0.5")),
            ollama_top_k=int(os.getenv("NEWS_RAG_OLLAMA_TOP_K", "10")),
            ollama_seed=int(os.getenv("NEWS_RAG_OLLAMA_SEED", "42")),
            ollama_max_output_tokens=int(
                os.getenv("NEWS_RAG_OLLAMA_MAX_OUTPUT_TOKENS", "512")
            ),
            min_evidence_score=float(
                os.getenv("NEWS_RAG_MIN_EVIDENCE_SCORE", "0.05")
            ),
            api_host=os.getenv("NEWS_RAG_API_HOST", "127.0.0.1"),
            api_port=int(os.getenv("NEWS_RAG_API_PORT", "8080")),
            source_sync_batch_size=int(
                os.getenv("NEWS_SOURCE_SYNC_BATCH_SIZE", "500")
            ),
        )
        settings.validate()
        return settings

    def validate(self) -> None:
        if self.answer_backend not in {"extractive", "iai", "ollama"}:
            raise ValueError(
                "NEWS_RAG_ANSWER_BACKEND must be 'extractive', 'iai', or 'ollama'"
            )
        if self.answer_backend == "iai" and not self.iai_api_key:
            raise ValueError(
                "NEWS_RAG_IAI_API_KEY must be configured when "
                "NEWS_RAG_ANSWER_BACKEND is 'iai'"
            )
        if not self.iai_url.strip():
            raise ValueError("NEWS_RAG_IAI_URL must not be empty")
        if not self.iai_model.strip():
            raise ValueError("NEWS_RAG_IAI_MODEL must not be empty")
        if self.iai_timeout <= 0:
            raise ValueError("NEWS_RAG_IAI_TIMEOUT must be positive")
        if not (0.0 <= self.iai_temperature <= 2.0):
            raise ValueError("NEWS_RAG_IAI_TEMPERATURE must be between 0 and 2")
        if not (0.0 < self.iai_top_p <= 1.0):
            raise ValueError("NEWS_RAG_IAI_TOP_P must be greater than 0 and at most 1")
        if self.iai_max_output_tokens <= 0:
            raise ValueError("NEWS_RAG_IAI_MAX_OUTPUT_TOKENS must be positive")
        if self.search_backend not in {"sqlite", "qdrant"}:
            raise ValueError("NEWS_RAG_SEARCH_BACKEND must be 'sqlite' or 'qdrant'")
        if self.qdrant_timeout <= 0:
            raise ValueError("NEWS_RAG_QDRANT_TIMEOUT must be positive")
        if not self.qdrant_parent_collection.strip():
            raise ValueError("NEWS_RAG_QDRANT_PARENT_COLLECTION must not be empty")
        if not self.qdrant_child_collection.strip():
            raise ValueError("NEWS_RAG_QDRANT_CHILD_COLLECTION must not be empty")
        if self.qdrant_parent_collection == self.qdrant_child_collection:
            raise ValueError("Qdrant parent and child collections must be different")
        if self.embedding_dimension <= 0:
            raise ValueError("NEWS_RAG_EMBEDDING_DIMENSION must be positive")
        if not (0.0 <= self.min_evidence_score <= 1.0):
            raise ValueError("NEWS_RAG_MIN_EVIDENCE_SCORE must be between 0 and 1")
        if not (0.0 <= self.ollama_temperature <= 2.0):
            raise ValueError("NEWS_RAG_OLLAMA_TEMPERATURE must be between 0 and 2")
        if not (0.0 < self.ollama_top_p <= 1.0):
            raise ValueError("NEWS_RAG_OLLAMA_TOP_P must be greater than 0 and at most 1")
        if self.ollama_top_k <= 0:
            raise ValueError("NEWS_RAG_OLLAMA_TOP_K must be positive")
        if self.ollama_max_output_tokens <= 0:
            raise ValueError("NEWS_RAG_OLLAMA_MAX_OUTPUT_TOKENS must be positive")
        if not (1 <= self.api_port <= 65535):
            raise ValueError("NEWS_RAG_API_PORT must be between 1 and 65535")
        if self.source_sync_batch_size <= 0:
            raise ValueError("NEWS_SOURCE_SYNC_BATCH_SIZE must be positive")

    def to_public_dict(self) -> dict[str, Any]:
        values = asdict(self)
        values["db_path"] = str(self.db_path)
        values["source_db_path"] = (
            str(self.source_db_path) if self.source_db_path else None
        )
        values["home_dir"] = str(self.home_dir)
        if values.get("qdrant_api_key"):
            values["qdrant_api_key"] = "***"
        if values.get("iai_api_key"):
            values["iai_api_key"] = "***"
        return values


def _resolve_runtime_path(value: str, home_dir: Path) -> Path:
    path = Path(value).expanduser()
    if str(path) == ":memory:":
        return path
    if not path.is_absolute():
        path = home_dir / path
    return path.resolve()


def _load_env_file(env_file: str | Path | None) -> Path | None:
    configured = env_file or os.getenv("NEWS_RAG_ENV_FILE")
    candidate = Path(configured).expanduser() if configured else Path.cwd() / ".env"
    if not candidate.is_absolute():
        candidate = Path.cwd() / candidate
    candidate = candidate.resolve()
    if not candidate.is_file():
        return None
    for raw_line in candidate.read_text(encoding="utf-8-sig").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].strip()
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {'"', "'"}:
            value = value[1:-1]
        if key:
            # The two database path variables are aliases. An explicitly set
            # legacy variable must therefore also override the new name from
            # the .env file, just as it would override the same variable name.
            if (
                key == "NEWS_RAG_INDEX_DB_PATH"
                and "NEWS_RAG_DB_PATH" in os.environ
            ):
                continue
            if (
                key == "NEWS_RAG_DB_PATH"
                and "NEWS_RAG_INDEX_DB_PATH" in os.environ
            ):
                continue
            os.environ.setdefault(key, value)
    return candidate
