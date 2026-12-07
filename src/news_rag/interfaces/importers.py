from __future__ import annotations

import csv
import hashlib
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Iterator, Mapping

from news_rag.domain.models import Article


FIELD_ALIASES: dict[str, tuple[str, ...]] = {
    "id": ("id", "article_id", "news_id", "uuid", "新聞id", "編號"),
    "title": ("title", "headline", "news_title", "標題", "新聞標題"),
    "content": (
        "content",
        "body",
        "text",
        "article_content",
        "content_full",
        "content_preview",
        "description",
        "內文",
        "內容",
        "新聞內文",
    ),
    "lead": ("lead", "summary", "abstract", "摘要", "導言"),
    "source": ("source", "publisher", "media", "來源", "媒體"),
    "published_at": (
        "published_at",
        "published_time",
        "publish_time",
        "date",
        "datetime",
        "發布時間",
        "日期",
    ),
    "updated_at": ("updated_at", "modified_at", "更新時間"),
    "url": ("url", "link", "news_url", "網址", "連結"),
}

SUPPORTED_ENCODINGS = ("utf-8-sig", "utf-8", "cp950", "big5")


@dataclass(frozen=True)
class ImportRecord:
    line_number: int
    article: Article | None = None
    error: str | None = None


@dataclass(frozen=True)
class ValidationReport:
    path: Path
    total_rows: int
    valid_rows: int
    issues: tuple[ImportRecord, ...]

    @property
    def invalid_rows(self) -> int:
        return len(self.issues)


def load_articles(path: str | Path) -> Iterable[Article]:
    """Load valid articles and stop at the first invalid input row."""
    for record in scan_articles(path):
        if record.error:
            raise ValueError(f"line {record.line_number}: {record.error}")
        assert record.article is not None
        yield record.article


def scan_articles(path: str | Path) -> Iterator[ImportRecord]:
    """Stream rows as either a normalized Article or a row-level error."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix in {".jsonl", ".ndjson"}:
        encoding = _detect_encoding(path)
        with path.open("r", encoding=encoding) as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                try:
                    data = json.loads(line)
                    if not isinstance(data, dict):
                        raise ValueError("JSON value must be an object")
                    article = _article_from_mapping(data, line_number)
                    yield ImportRecord(line_number=line_number, article=article)
                except (json.JSONDecodeError, ValueError) as exc:
                    yield ImportRecord(line_number=line_number, error=str(exc))
        return
    if suffix == ".csv":
        encoding = _detect_encoding(path)
        with path.open("r", encoding=encoding, newline="") as handle:
            reader = csv.DictReader(handle)
            if not reader.fieldnames:
                yield ImportRecord(line_number=1, error="CSV header is missing")
                return
            for line_number, data in enumerate(reader, start=2):
                try:
                    article = _article_from_mapping(data, line_number)
                    yield ImportRecord(line_number=line_number, article=article)
                except ValueError as exc:
                    yield ImportRecord(line_number=line_number, error=str(exc))
        return
    raise ValueError("supported import formats are .jsonl, .ndjson and .csv")


def validate_articles(path: str | Path, max_issues: int = 100) -> ValidationReport:
    source = Path(path)
    total = 0
    valid = 0
    issues: list[ImportRecord] = []
    for record in scan_articles(source):
        total += 1
        if record.article is not None:
            valid += 1
        elif len(issues) < max_issues:
            issues.append(record)
    return ValidationReport(
        path=source,
        total_rows=total,
        valid_rows=valid,
        issues=tuple(issues),
    )


def _article_from_mapping(data: Mapping[str, object], line_number: int) -> Article:
    data = _flatten_mapping(data)
    normalized = {
        str(key).strip().lower(): value
        for key, value in data.items()
        if key is not None
    }
    title = _text(_pick(normalized, "title"))
    content = _text(_pick(normalized, "content"))
    if not title or not content:
        missing = [
            name
            for name, value in (("title", title), ("content", content))
            if not value
        ]
        raise ValueError("missing required field(s): " + ", ".join(missing))
    published_at = _parse_datetime(_pick(normalized, "published_at"))
    url = _text(_pick(normalized, "url"))
    article_id = _text(_pick(normalized, "id")) or _stable_article_id(
        title=title,
        content=content,
        published_at=published_at,
        url=url,
    )
    return Article(
        id=article_id,
        title=title,
        content=content,
        lead=_text(_pick(normalized, "lead")),
        source=_text(_pick(normalized, "source")),
        published_at=published_at,
        url=url,
        updated_at=_parse_datetime(_pick(normalized, "updated_at"))
        or datetime.now(timezone.utc),
    )


def _flatten_mapping(data: Mapping[str, object]) -> Mapping[str, object]:
    """Flatten the news-scoring dataset's nested input/metadata envelope."""
    nested_input = data.get("input")
    if not isinstance(nested_input, Mapping):
        return data
    flattened: dict[str, object] = dict(nested_input)
    if data.get("id") is not None:
        flattened.setdefault("id", data["id"])
    metadata = data.get("metadata")
    if isinstance(metadata, Mapping):
        for key in ("source", "published_at", "url", "updated_at"):
            if metadata.get(key) is not None:
                flattened.setdefault(key, metadata[key])
    return flattened


def _pick(data: Mapping[str, object], field: str) -> object | None:
    for alias in FIELD_ALIASES[field]:
        value = data.get(alias.lower())
        if value is not None and _text(value):
            return value
    return None


def _text(value: object | None) -> str:
    return "" if value is None else str(value).strip()


def _stable_article_id(
    title: str,
    content: str,
    published_at: datetime | None,
    url: str,
) -> str:
    identity = url or "\n".join(
        (title, published_at.isoformat() if published_at else "", content)
    )
    digest = hashlib.sha256(identity.encode("utf-8")).hexdigest()[:24]
    return f"generated-{digest}"


def _detect_encoding(path: Path) -> str:
    sample = path.read_bytes()[:65536]
    for encoding in SUPPORTED_ENCODINGS:
        try:
            sample.decode(encoding)
            return encoding
        except UnicodeDecodeError:
            continue
    raise ValueError(
        f"cannot decode {path.name}; supported encodings: "
        + ", ".join(SUPPORTED_ENCODINGS)
    )


def _parse_datetime(value: object | None) -> datetime | None:
    if value is None or _text(value) == "":
        return None
    if isinstance(value, datetime):
        return value
    text = _text(value)
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        return datetime.fromisoformat(text)
    except ValueError:
        pass
    for date_format in (
        "%Y/%m/%d",
        "%Y-%m-%d",
        "%Y/%m/%d %H:%M:%S",
        "%Y-%m-%d %H:%M:%S",
        "%Y/%m/%d %H:%M",
        "%Y-%m-%d %H:%M",
    ):
        try:
            return datetime.strptime(text, date_format)
        except ValueError:
            continue
    raise ValueError(f"invalid datetime: {value}")
