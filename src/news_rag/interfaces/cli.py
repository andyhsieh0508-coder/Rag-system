from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

from news_rag.bootstrap import AppContainer, build_news_source
from news_rag.config import Settings
from news_rag.interfaces.api import serve
from news_rag.interfaces.importers import scan_articles, validate_articles


def _configure_console_encoding() -> None:
    """Keep Unicode CLI output valid on Windows code-page consoles."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            reconfigure(encoding="utf-8", errors="replace")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="news-rag")
    subparsers = parser.add_subparsers(dest="command", required=True)

    demo = subparsers.add_parser("demo", help="load sample news, index and ask")
    demo.add_argument(
        "question",
        nargs="?",
        default="台積電在美國有什麼投資計畫？",
    )
    demo.add_argument("--sample", default="sample_data/news.jsonl")

    importer = subparsers.add_parser("import", help="import JSONL or CSV articles")
    importer.add_argument("path")
    importer.add_argument("--index", action="store_true")
    importer.add_argument(
        "--skip-errors",
        action="store_true",
        help="import valid rows and report invalid rows instead of stopping",
    )

    validator = subparsers.add_parser(
        "validate", help="validate a JSONL or CSV file without writing to the database"
    )
    validator.add_argument("path")

    index = subparsers.add_parser("index", help="index pending articles")
    index.add_argument("--batch-size", type=int, default=100)

    subparsers.add_parser("reindex", help="rebuild the local search index")

    subparsers.add_parser(
        "source-check", help="validate the configured read-only news database"
    )

    sync = subparsers.add_parser(
        "sync", help="sync title and content from the configured news database"
    )
    mode = sync.add_mutually_exclusive_group()
    mode.add_argument("--full", action="store_true", help="read all indexable news")
    mode.add_argument(
        "--incremental",
        action="store_true",
        help="continue after the saved source cursor (default)",
    )
    sync.add_argument("--index", action="store_true", help="index changed articles")
    sync.add_argument("--batch-size", type=int)

    ask = subparsers.add_parser("ask", help="ask a question")
    ask.add_argument("question")
    ask.add_argument("--json", action="store_true")
    ask.add_argument(
        "--llm",
        action="store_true",
        help="generate a synthesized answer with the local Ollama model",
    )
    ask.add_argument("--model", help="Ollama model name, for example qwen3:1.7b")

    api = subparsers.add_parser("serve", help="start the local HTTP API")
    api.add_argument("--host", help="override NEWS_RAG_API_HOST")
    api.add_argument("--port", type=int, help="override NEWS_RAG_API_PORT")

    subparsers.add_parser(
        "show-config", help="print the effective portable runtime configuration"
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    _configure_console_encoding()
    args = build_parser().parse_args(argv)
    settings = Settings.from_env()
    if args.command == "show-config":
        print(json.dumps(settings.to_public_dict(), ensure_ascii=False, indent=2))
        return 0
    if args.command == "validate":
        report = validate_articles(Path(args.path))
        print(
            f"Rows={report.total_rows} valid={report.valid_rows} "
            f"invalid={report.invalid_rows}"
        )
        for issue in report.issues:
            print(f"- line {issue.line_number}: {issue.error}")
        return 1 if report.invalid_rows else 0
    if args.command == "source-check":
        try:
            status = build_news_source(settings).check()
        except (FileNotFoundError, ValueError) as exc:
            print(f"Source check failed: {exc}", file=sys.stderr)
            return 1
        print(json.dumps(status.__dict__, ensure_ascii=False, indent=2))
        return 0
    if args.command == "ask" and args.llm:
        settings = replace(
            settings,
            answer_backend="ollama",
            ollama_model=args.model or settings.ollama_model,
        )
    container = AppContainer.build(settings)
    if args.command == "demo":
        imported, _ = _import(container, Path(args.sample))
        indexed = container.indexing.index_changed()
        print(f"Imported {imported} articles; indexed {indexed} articles.")
        _print_answer(container, args.question, as_json=False)
        return 0
    if args.command == "import":
        imported, errors = _import(
            container, Path(args.path), skip_errors=args.skip_errors
        )
        print(f"Imported {imported} articles; skipped {errors} invalid rows.")
        if args.index:
            indexed = container.indexing.index_changed()
            print(f"Indexed {indexed} articles.")
        return 0
    if args.command == "index":
        indexed = container.indexing.index_changed(args.batch_size)
        print(f"Indexed {indexed} articles.")
        return 0
    if args.command == "reindex":
        container.store.reset_index_status()
        container.search_index.reset()
        indexed = container.indexing.index_changed()
        print(f"Reindexed {indexed} articles.")
        return 0
    if args.command == "sync":
        if container.sync_news is None:
            print(
                "Sync failed: NEWS_SOURCE_SQLITE_PATH is not configured",
                file=sys.stderr,
            )
            return 1
        result = container.sync_news.sync(
            full=args.full,
            build_index=args.index,
            batch_size=args.batch_size or settings.source_sync_batch_size,
        )
        print(json.dumps(_sync_result_dict(result), ensure_ascii=False, indent=2))
        return 0
    if args.command == "ask":
        _print_answer(container, args.question, args.json)
        return 0
    if args.command == "serve":
        serve(
            container,
            args.host or settings.api_host,
            args.port or settings.api_port,
        )
        return 0
    return 2


def _import(
    container: AppContainer, path: Path, skip_errors: bool = False
) -> tuple[int, int]:
    count = 0
    errors = 0
    for record in scan_articles(path):
        if record.error:
            errors += 1
            if not skip_errors:
                raise ValueError(f"line {record.line_number}: {record.error}")
            print(f"Skipped line {record.line_number}: {record.error}", file=sys.stderr)
            continue
        assert record.article is not None
        normalized = container.indexing.prepare_article(record.article)
        container.store.upsert(normalized)
        count += 1
    return count, errors


def _print_answer(container: AppContainer, question: str, as_json: bool) -> None:
    result = container.ask_questions.ask(question)
    if as_json:
        print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
        return
    print(f"\nQuestion: {question}\n")
    print(result.answer)
    if result.citations:
        print("\nSources:")
        for citation in result.citations:
            published = citation.published_at.date().isoformat() if citation.published_at else ""
            print(f"- {citation.title} | {citation.source} | {published} | {citation.url}")
    print(
        f"\nstatus={result.evidence_status.value} "
        f"request_id={result.request_id} latency_ms={result.latency_ms}"
    )


def _sync_result_dict(result) -> dict:
    return {
        "mode": result.mode,
        "synced_articles": result.synced_articles,
        "indexed_articles": result.indexed_articles,
        "batches": result.batches,
        "cursor": (
            {
                "updated_at": result.cursor.updated_at,
                "article_id": result.cursor.article_id,
            }
            if result.cursor
            else None
        ),
    }


if __name__ == "__main__":
    sys.exit(main())

