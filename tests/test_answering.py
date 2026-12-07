from news_rag.application.qa import CitationVerifier, EvidenceGatePolicy
from news_rag.domain.models import ArticleChunk, Evidence, EvidenceStatus


def make_evidence(
    article_id: str, title: str, text: str = "測試證據"
) -> Evidence:
    return Evidence(
        article_id=article_id,
        title=title,
        source="測試新聞",
        published_at=None,
        url=f"https://example.com/{article_id}",
        chunks=[
            ArticleChunk(
                id=f"{article_id}:0",
                article_id=article_id,
                index=0,
                text=text,
            )
        ],
        score=1.0,
    )


def test_citation_verifier_keeps_only_evidence_used_by_answer():
    evidence = [make_evidence("a1", "第一篇"), make_evidence("a2", "第二篇")]

    citations = CitationVerifier().build_and_verify(
        "結論來自第二篇新聞。[E2]", evidence
    )

    assert [citation.article_id for citation in citations] == ["a2"]


def test_citation_verifier_rejects_unknown_markers():
    evidence = [make_evidence("a1", "第一篇")]

    citations = CitationVerifier().build_and_verify("沒有有效引用。[E9]", evidence)

    assert citations == []


def test_lexical_evidence_gate_rejects_unrelated_dense_hits():
    evidence = [make_evidence("a1", "台股ETF報酬", "投資人關注ETF年度績效。")]
    gate = EvidenceGatePolicy(
        min_score=0.01,
        require_lexical_grounding=True,
    )

    status = gate.evaluate("火星幼稚園什麼時候開幕？", evidence)

    assert status == EvidenceStatus.INSUFFICIENT


def test_lexical_evidence_gate_accepts_grounded_question():
    evidence = [
        make_evidence(
            "a1",
            "台積電亞利桑那州擴產",
            "台積電將增資美國亞利桑那州晶圓廠。",
        )
    ]
    gate = EvidenceGatePolicy(
        min_score=0.01,
        require_lexical_grounding=True,
    )

    status = gate.evaluate("台積電在美國有什麼擴產計畫？", evidence)

    assert status == EvidenceStatus.SUFFICIENT
