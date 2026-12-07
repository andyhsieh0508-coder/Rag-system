from __future__ import annotations

import re
import unicodedata


_CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
_LATIN_RE = re.compile(r"[a-zA-Z0-9]+(?:[._-][a-zA-Z0-9]+)*")


def normalize_for_search(text: str) -> str:
    return unicodedata.normalize("NFKC", text).lower().strip()


def tokenize(text: str) -> list[str]:
    """Tokenize mixed Traditional Chinese and Latin text without external packages.

    CJK unigrams preserve names and stock terms; adjacent CJK bigrams improve
    lexical specificity for BM25 and the deterministic local embedding.
    """

    normalized = normalize_for_search(text)
    tokens = _LATIN_RE.findall(normalized)
    cjk_chars = _CJK_RE.findall(normalized)
    tokens.extend(cjk_chars)
    tokens.extend(a + b for a, b in zip(cjk_chars, cjk_chars[1:]))
    return tokens


def estimate_tokens(text: str) -> int:
    cjk_count = len(_CJK_RE.findall(text))
    latin_count = len(_LATIN_RE.findall(text))
    punctuation = len(re.findall(r"[^\w\s\u3400-\u9fff]", text))
    return cjk_count + latin_count + max(0, punctuation // 3)


def split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[。！？!?；;])\s*|\n+", text)
    return [part.strip() for part in parts if part and part.strip()]

