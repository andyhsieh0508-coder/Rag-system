import json
from pathlib import Path

import pytest

from news_rag.config import Settings
from news_rag.interfaces.cli import main


def test_relative_database_path_is_resolved_from_configured_home(monkeypatch):
    home = Path.cwd() / "portable-runtime"
    monkeypatch.setenv("NEWS_RAG_HOME", str(home))
    monkeypatch.setenv("NEWS_RAG_DB_PATH", "indexes/custom.db")
    monkeypatch.setenv("NEWS_SOURCE_SQLITE_PATH", "website/data/app.db")
    monkeypatch.setenv("NEWS_RAG_API_HOST", "0.0.0.0")
    monkeypatch.setenv("NEWS_RAG_API_PORT", "9090")

    settings = Settings.from_env(env_file="missing-test.env")

    assert settings.home_dir == home.resolve()
    assert settings.db_path == (home / "indexes/custom.db").resolve()
    assert settings.source_db_path == (home / "website/data/app.db").resolve()
    assert settings.api_host == "0.0.0.0"
    assert settings.api_port == 9090


def test_invalid_api_port_is_rejected(monkeypatch):
    monkeypatch.setenv("NEWS_RAG_API_PORT", "70000")

    with pytest.raises(ValueError, match="NEWS_RAG_API_PORT"):
        Settings.from_env(env_file="missing-test.env")


def test_conservative_ollama_defaults_are_used(monkeypatch):
    for name in (
        "NEWS_RAG_OLLAMA_TEMPERATURE",
        "NEWS_RAG_OLLAMA_TOP_P",
        "NEWS_RAG_OLLAMA_TOP_K",
        "NEWS_RAG_OLLAMA_SEED",
        "NEWS_RAG_OLLAMA_MAX_OUTPUT_TOKENS",
    ):
        monkeypatch.delenv(name, raising=False)

    settings = Settings.from_env(env_file="missing-test.env")

    assert settings.ollama_temperature == 0.0
    assert settings.ollama_top_p == 0.5
    assert settings.ollama_top_k == 10
    assert settings.ollama_seed == 42
    assert settings.ollama_max_output_tokens == 512


def test_invalid_ollama_temperature_is_rejected(monkeypatch):
    monkeypatch.setenv("NEWS_RAG_OLLAMA_TEMPERATURE", "2.1")

    with pytest.raises(ValueError, match="NEWS_RAG_OLLAMA_TEMPERATURE"):
        Settings.from_env(env_file="missing-test.env")


def test_iai_settings_are_loaded_and_api_key_is_redacted(monkeypatch):
    monkeypatch.setenv("NEWS_RAG_ANSWER_BACKEND", "iai")
    monkeypatch.setenv("NEWS_RAG_IAI_API_KEY", "secret")
    monkeypatch.setenv("NEWS_RAG_IAI_MODEL", "Furen-large")

    settings = Settings.from_env(env_file="missing-test.env")

    assert settings.answer_backend == "iai"
    assert settings.iai_url == "https://www.iai.nkust.edu.tw/aihub"
    assert settings.iai_model == "Furen-large"
    assert settings.to_public_dict()["iai_api_key"] == "***"


def test_iai_backend_requires_api_key(monkeypatch):
    monkeypatch.setenv("NEWS_RAG_ANSWER_BACKEND", "iai")
    monkeypatch.delenv("NEWS_RAG_IAI_API_KEY", raising=False)

    with pytest.raises(ValueError, match="NEWS_RAG_IAI_API_KEY"):
        Settings.from_env(env_file="missing-test.env")


def test_qdrant_settings_are_loaded_and_api_key_is_redacted(monkeypatch):
    monkeypatch.setenv("NEWS_RAG_SEARCH_BACKEND", "qdrant")
    monkeypatch.setenv("NEWS_RAG_QDRANT_URL", "http://qdrant.test:6333")
    monkeypatch.setenv("NEWS_RAG_QDRANT_API_KEY", "secret")
    monkeypatch.setenv("NEWS_RAG_QDRANT_PARENT_COLLECTION", "parents-v2")
    monkeypatch.setenv("NEWS_RAG_QDRANT_CHILD_COLLECTION", "children-v2")

    settings = Settings.from_env(env_file="missing-test.env")

    assert settings.search_backend == "qdrant"
    assert settings.qdrant_url == "http://qdrant.test:6333"
    assert settings.qdrant_parent_collection == "parents-v2"
    assert settings.qdrant_child_collection == "children-v2"
    assert settings.to_public_dict()["qdrant_api_key"] == "***"


def test_qdrant_collections_must_be_different(monkeypatch):
    monkeypatch.setenv("NEWS_RAG_QDRANT_PARENT_COLLECTION", "news")
    monkeypatch.setenv("NEWS_RAG_QDRANT_CHILD_COLLECTION", "news")

    with pytest.raises(ValueError, match="must be different"):
        Settings.from_env(env_file="missing-test.env")


def test_show_config_does_not_create_database(monkeypatch, capsys):
    target = (Path.cwd() / "data/config-command-test.db").resolve()
    monkeypatch.setenv("NEWS_RAG_HOME", str(Path.cwd()))
    monkeypatch.setenv("NEWS_RAG_DB_PATH", "data/config-command-test.db")
    assert not target.exists()

    exit_code = main(["show-config"])
    output = json.loads(capsys.readouterr().out)

    assert exit_code == 0
    assert output["db_path"] == str(target)
    assert not target.exists()
