from __future__ import annotations

import time
import uuid
from typing import Any, TypedDict

from news_rag.application.qa import (
    AnswerGenerator,
    CitationVerifier,
    EvidenceGatePolicy,
    QueryRewriteService,
    RuleBasedQueryAnalyzer,
)
from news_rag.application.retrieval import RetrievalService
from news_rag.domain.models import (
    AnswerResult,
    EvidenceStatus,
    InvalidQueryError,
    NO_RELEVANT_DATA_ANSWER,
    QueryPlan,
    RetrievalResult,
)


class QAState(TypedDict, total=False):
    request_id: str
    question: str
    started_at: float
    query_plan: QueryPlan
    retrieval_result: RetrievalResult
    evidence_status: EvidenceStatus
    attempt_count: int
    draft_answer: str
    final_answer: str
    citations: list
    errors: list[str]


class QANodes:
    def __init__(
        self,
        analyzer: RuleBasedQueryAnalyzer,
        retrieval: RetrievalService,
        gate: EvidenceGatePolicy,
        rewriter: QueryRewriteService,
        generator: AnswerGenerator,
        citation_verifier: CitationVerifier,
    ) -> None:
        self.analyzer = analyzer
        self.retrieval = retrieval
        self.gate = gate
        self.rewriter = rewriter
        self.generator = generator
        self.citation_verifier = citation_verifier

    def validate_request(self, state: QAState) -> dict[str, Any]:
        question = str(state.get("question", "")).strip()
        if not question:
            raise InvalidQueryError("question must not be empty")
        if len(question) > 2000:
            raise InvalidQueryError("question exceeds 2000 characters")
        return {
            "question": question,
            "request_id": state.get("request_id") or f"req_{uuid.uuid4().hex[:12]}",
            "started_at": state.get("started_at") or time.perf_counter(),
            "attempt_count": state.get("attempt_count", 0),
            "errors": state.get("errors", []),
        }

    def analyze_query(self, state: QAState) -> dict[str, Any]:
        return {"query_plan": self.analyzer.analyze(state["question"])}

    def retrieve(self, state: QAState) -> dict[str, Any]:
        return {"retrieval_result": self.retrieval.retrieve(state["query_plan"])}

    def evidence_gate(self, state: QAState) -> dict[str, Any]:
        status = self.gate.evaluate(
            state["question"], state["retrieval_result"].evidence
        )
        return {"evidence_status": status}

    def rewrite_query(self, state: QAState) -> dict[str, Any]:
        return {
            "query_plan": self.rewriter.rewrite(state["query_plan"]),
            "attempt_count": state.get("attempt_count", 0) + 1,
        }

    def no_evidence(self, state: QAState) -> dict[str, Any]:
        return {
            "final_answer": NO_RELEVANT_DATA_ANSWER,
            "citations": [],
        }

    def generate_answer(self, state: QAState) -> dict[str, Any]:
        evidence = state["retrieval_result"].evidence
        answer = self.generator.generate(state["question"], evidence)
        return {"draft_answer": answer}

    def verify_answer(self, state: QAState) -> dict[str, Any]:
        evidence = state["retrieval_result"].evidence
        if self.citation_verifier.is_no_evidence_answer(state["draft_answer"]):
            return {
                "final_answer": NO_RELEVANT_DATA_ANSWER,
                "citations": [],
                "evidence_status": EvidenceStatus.INSUFFICIENT,
            }
        citations = self.citation_verifier.build_and_verify(
            state["draft_answer"], evidence
        )
        return {
            "final_answer": state["draft_answer"],
            "citations": citations,
        }


class LocalQAGraph:
    """Fallback runner with the same state transitions as the LangGraph graph."""

    def __init__(self, nodes: QANodes) -> None:
        self.nodes = nodes

    def invoke(self, input_state: dict[str, Any], config: dict | None = None) -> QAState:
        state: QAState = dict(input_state)
        state.update(self.nodes.validate_request(state))
        state.update(self.nodes.analyze_query(state))
        state.update(self.nodes.retrieve(state))
        state.update(self.nodes.evidence_gate(state))
        if state["evidence_status"] != EvidenceStatus.SUFFICIENT:
            state.update(self.nodes.rewrite_query(state))
            state.update(self.nodes.retrieve(state))
            state.update(self.nodes.evidence_gate(state))
        if state["evidence_status"] != EvidenceStatus.SUFFICIENT:
            state.update(self.nodes.no_evidence(state))
            return state
        state.update(self.nodes.generate_answer(state))
        state.update(self.nodes.verify_answer(state))
        return state


def build_qa_graph(nodes: QANodes):
    try:
        from langgraph.graph import END, START, StateGraph
    except ImportError:
        return LocalQAGraph(nodes)

    workflow = StateGraph(QAState)
    workflow.add_node("validate_request", nodes.validate_request)
    workflow.add_node("analyze_query", nodes.analyze_query)
    workflow.add_node("retrieve", nodes.retrieve)
    workflow.add_node("evidence_gate", nodes.evidence_gate)
    workflow.add_node("rewrite_query", nodes.rewrite_query)
    workflow.add_node("no_evidence", nodes.no_evidence)
    workflow.add_node("generate_answer", nodes.generate_answer)
    workflow.add_node("verify_answer", nodes.verify_answer)
    workflow.add_edge(START, "validate_request")
    workflow.add_edge("validate_request", "analyze_query")
    workflow.add_edge("analyze_query", "retrieve")
    workflow.add_edge("retrieve", "evidence_gate")

    def gate_route(state: QAState) -> str:
        if state["evidence_status"] == EvidenceStatus.SUFFICIENT:
            return "generate_answer"
        if state.get("attempt_count", 0) < 1:
            return "rewrite_query"
        return "no_evidence"

    workflow.add_conditional_edges(
        "evidence_gate",
        gate_route,
        {
            "generate_answer": "generate_answer",
            "rewrite_query": "rewrite_query",
            "no_evidence": "no_evidence",
        },
    )
    workflow.add_edge("rewrite_query", "retrieve")
    workflow.add_edge("generate_answer", "verify_answer")
    workflow.add_edge("verify_answer", END)
    workflow.add_edge("no_evidence", END)
    return workflow.compile()


class AskQuestionService:
    def __init__(self, graph) -> None:
        self.graph = graph

    def ask(self, question: str, request_id: str | None = None) -> AnswerResult:
        started = time.perf_counter()
        state = self.graph.invoke(
            {"question": question, "request_id": request_id, "started_at": started}
        )
        plan = state["query_plan"]
        elapsed = int((time.perf_counter() - started) * 1000)
        return AnswerResult(
            request_id=state["request_id"],
            answer=state["final_answer"],
            query_type=plan.query_type,
            evidence_status=state["evidence_status"],
            citations=state.get("citations", []),
            latency_ms=elapsed,
        )

