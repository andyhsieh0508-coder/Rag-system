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
