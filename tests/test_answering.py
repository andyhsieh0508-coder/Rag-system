import json

from news_rag.application.graph import QANodes
from news_rag.application.qa import (
    AnswerGenerator,
    CitationVerifier,
    EvidenceGatePolicy,
    RuleBasedQueryAnalyzer,
)
from news_rag.domain.models import (
    ArticleChunk,
    Evidence,
    EvidenceStatus,
    NO_RELEVANT_DATA_ANSWER,
    RetrievalResult,
)
from news_rag.infrastructure.answer_models import (
    IAIAnswerModel,
    OllamaAnswerModel,
    SYSTEM_PROMPT,
)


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


class RecordingAnswerModel:
    def __init__(self) -> None:
        self.evidence_text = ""

    def generate(self, question: str, evidence_text: str) -> str:
        self.evidence_text = evidence_text
        return "ok"


def test_answer_generator_sends_top_ten_full_articles_capped_at_1000_chars():
    model = RecordingAnswerModel()
    generator = AnswerGenerator(model)
    evidence = [
        Evidence(
            article_id=f"a{index}",
            title=f"Article {index}",
            source="Test",
            published_at=None,
            url="",
            chunks=[],
            score=float(20 - index),
            full_content="x" * 1200,
        )
        for index in range(1, 13)
    ]

    assert generator.generate("question", evidence) == "ok"
    assert "[E10]" in model.evidence_text
    assert "[E11]" not in model.evidence_text
    assert model.evidence_text.count("x") == 10_000


def test_ollama_answer_model_uses_conservative_generation_options(monkeypatch):
    captured: dict = {}

    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, traceback):
            return False

        def read(self):
            return json.dumps({"message": {"content": "answer [E1]"}}).encode()

    def fake_urlopen(request, timeout):
        captured.update(json.loads(request.data.decode("utf-8")))
        return FakeResponse()

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)

    answer = OllamaAnswerModel().generate("question", "[E1] evidence")

    assert answer == "answer [E1]"
    assert captured["messages"] == [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "使用者問題：\nquestion\n\n新聞資料：\n[E1] evidence"},
    ]
    assert captured["options"] == {
        "temperature": 0.0,
        "top_p": 0.5,
        "top_k": 10,
        "seed": 42,
        "num_predict": 512,
    }


def test_iai_answer_model_calls_official_chat_completions_endpoint(monkeypatch):
    captured: dict = {}

    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, traceback):
            return False

        def read(self):
            return json.dumps(
                {"choices": [{"message": {"content": "answer [E1]"}}]}
            ).encode()

    def fake_urlopen(request, timeout):
        captured["url"] = request.full_url
        captured["authorization"] = request.get_header("Authorization")
        captured["timeout"] = timeout
        captured["payload"] = json.loads(request.data.decode("utf-8"))
        return FakeResponse()

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)

    answer = IAIAnswerModel(api_key="test-secret").generate(
        "question", "[E1] evidence"
    )

    assert answer == "answer [E1]"
    assert captured["url"] == (
        "https://www.iai.nkust.edu.tw/aihub/v1/chat/completions"
    )
    assert captured["authorization"] == "Bearer test-secret"
    assert captured["timeout"] == 180.0
    assert captured["payload"]["messages"] == [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "使用者問題：\nquestion\n\n新聞資料：\n[E1] evidence"},
    ]
    assert captured["payload"]["model"] == "Furen-std"
    assert captured["payload"]["temperature"] == 0.0
    assert captured["payload"]["top_p"] == 0.5
    assert captured["payload"]["max_tokens"] == 512


def test_prompt_requires_inline_citations_and_adaptive_layout():
    headings = ("[輸入說明]", "[任務說明]", "[限制說明]", "[輸出說明]")
    positions = [SYSTEM_PROMPT.index(heading) for heading in headings]
    assert positions == sorted(positions)
    assert "時間範圍、比較條件" in SYSTEM_PROMPT
    assert "每項可驗證的主張後都要附上直接支持它的新聞編號" in SYSTEM_PROMPT
    assert "只能引用輸入中有提供的編號" in SYSTEM_PROMPT
    assert "部分問題缺乏證據時，回答有依據的部分" in SYSTEM_PROMPT
    assert "只輸出一份繁體中文回答" in SYSTEM_PROMPT
    assert "自行設計版面" in SYSTEM_PROMPT
    assert NO_RELEVANT_DATA_ANSWER in SYSTEM_PROMPT


def test_llm_no_evidence_answer_downgrades_evidence_status():
    evidence = [make_evidence("a1", "相似但不吻合的新聞")]
    nodes = QANodes(
        analyzer=None,
        retrieval=None,
        gate=None,
        rewriter=None,
        generator=None,
        citation_verifier=CitationVerifier(),
    )

    result = nodes.verify_answer(
        {
            "draft_answer": f"判斷結果：{NO_RELEVANT_DATA_ANSWER}",
            "retrieval_result": RetrievalResult(candidates=[], evidence=evidence),
        }
    )

    assert result == {
        "final_answer": NO_RELEVANT_DATA_ANSWER,
        "citations": [],
        "evidence_status": EvidenceStatus.INSUFFICIENT,
    }


def test_query_analyzer_parses_explicit_year():
    plan = RuleBasedQueryAnalyzer().analyze("台積電2024年新聞")

    assert plan.filters.start_date.isoformat() == "2024-01-01"
    assert plan.filters.end_date.isoformat() == "2024-12-31"


def test_query_analyzer_parses_year_and_month_with_or_without_year_suffix():
    analyzer = RuleBasedQueryAnalyzer()

    compact = analyzer.analyze("2026年11月聯電的新聞")
    spaced = analyzer.analyze("2026 11月聯電的新聞")

    for plan in (compact, spaced):
        assert plan.filters.start_date.isoformat() == "2026-11-01"
        assert plan.filters.end_date.isoformat() == "2026-11-30"
