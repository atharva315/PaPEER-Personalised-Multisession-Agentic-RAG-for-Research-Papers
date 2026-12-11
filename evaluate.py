import json
import sys
from pathlib import Path
from typing import List
from uuid import uuid4

sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")

from deepeval import evaluate
from deepeval.evaluate import AsyncConfig
from deepeval.metrics import (
    AnswerRelevancyMetric,
    ContextualPrecisionMetric,
    ContextualRecallMetric,
    ContextualRelevancyMetric,
    FaithfulnessMetric,
)
from deepeval.models import DeepEvalBaseEmbeddingModel, GeminiModel
from deepeval.synthesizer import Synthesizer
from deepeval.synthesizer.config import ContextConstructionConfig
from deepeval.test_case import LLMTestCase
from langchain_core.messages import HumanMessage
from langchain_google_genai import GoogleGenerativeAIEmbeddings

from backend.config import (
    GOOGLE_API_KEY,
    GEMINI_CHAT_MODEL,
    GEMINI_EMBEDDING_MODEL,
    GEMINI_EMBEDDING_DIM,
)
from backend.llm_utils import content_to_text
from backend.paper_loader import load_document
from backend.rag_graph import build_graph
from backend.vector_store import add_paper


PDF_PATH = Path("documents/Openclaw_Research_Report.pdf")
GOLDENS_FILE = Path("goldens.json")
MAX_CONTEXTS = 5
GOLDENS_PER_CONTEXT = 2
METRIC_THRESHOLD = 0.7


class GeminiDeepEvalEmbedding(DeepEvalBaseEmbeddingModel):
    """Adapter that lets DeepEval's synthesizer use PaPEER's Gemini embeddings."""

    def __init__(self) -> None:
        self.embedding_model = GoogleGenerativeAIEmbeddings(
            model=GEMINI_EMBEDDING_MODEL,
            google_api_key=GOOGLE_API_KEY,
            output_dimensionality=GEMINI_EMBEDDING_DIM,
        )

    def load_model(self):
        return self.embedding_model

    def embed_text(self, text: str) -> List[float]:
        return self.load_model().embed_query(
            text,
            task_type="RETRIEVAL_QUERY",
            output_dimensionality=GEMINI_EMBEDDING_DIM,
        )

    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        return self.load_model().embed_documents(
            texts,
            task_type="RETRIEVAL_DOCUMENT",
            output_dimensionality=GEMINI_EMBEDDING_DIM,
        )

    async def a_embed_text(self, text: str) -> List[float]:
        # DeepEval permits synchronous fallback when an async embedder is unavailable.
        return self.embed_text(text)

    async def a_embed_texts(self, texts: List[str]) -> List[List[float]]:
        return self.embed_texts(texts)

    def get_model_name(self) -> str:
        return f"{GEMINI_EMBEDDING_MODEL}-{GEMINI_EMBEDDING_DIM}"


def build_judge_model() -> GeminiModel:
    return GeminiModel(
        model=GEMINI_CHAT_MODEL,
        api_key=GOOGLE_API_KEY,
    )


def generate_goldens(judge_model: GeminiModel) -> list[dict]:
    if not PDF_PATH.exists():
        raise FileNotFoundError(f"Evaluation source PDF not found: {PDF_PATH}")

    synthesizer = Synthesizer(
        model=judge_model,
        max_concurrent=2,
    )
    goldens = synthesizer.generate_goldens_from_docs(
        document_paths=[str(PDF_PATH)],
        include_expected_output=True,
        max_goldens_per_context=GOLDENS_PER_CONTEXT,
        context_construction_config=ContextConstructionConfig(
            max_contexts_per_document=MAX_CONTEXTS,
            embedder=GeminiDeepEvalEmbedding(),
        ),
    )

    pairs = [
        {"input": golden.input, "expected_output": golden.expected_output}
        for golden in goldens
        if golden.input and golden.expected_output
    ]
    GOLDENS_FILE.write_text(
        json.dumps(pairs, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return pairs


def load_goldens() -> list[dict]:
    if not GOLDENS_FILE.exists():
        raise FileNotFoundError(f"Evaluation dataset not found: {GOLDENS_FILE}")
    pairs = json.loads(GOLDENS_FILE.read_text(encoding="utf-8"))
    if not isinstance(pairs, list) or not pairs:
        raise ValueError(f"{GOLDENS_FILE} must contain a non-empty JSON list.")
    return pairs


def run_rag_query(graph, query: str, session_id: str) -> tuple[str, list[str]]:
    config = {"configurable": {"thread_id": str(session_id)}}
    final_state = graph.invoke(
        {
            "messages": [HumanMessage(content=query)],
            "session_id": session_id,
            "query": query,
            "route": None,
            "retrieved_docs": [],
            "retrieval_attempts": 0,
            "claim_verdict": None,
            "claim_source": None,
            "superseding_papers": [],
            "answer": None,
            "is_relevant": None,
            "rewrite_count": 0,
        },
        config=config,
    )
    answer = content_to_text(final_state.get("answer"))
    retrieval_context = [
        doc.page_content
        for doc in (final_state.get("retrieved_docs") or [])
    ]
    return answer, retrieval_context


def main() -> None:
    judge_model = build_judge_model()
    pairs = load_goldens() if GOLDENS_FILE.exists() else generate_goldens(judge_model)

    docs = load_document(str(PDF_PATH))
    graph = build_graph(db_path="eval_checkpoints.db")

    metrics = [
        ContextualPrecisionMetric(threshold=METRIC_THRESHOLD, model=judge_model),
        ContextualRecallMetric(threshold=METRIC_THRESHOLD, model=judge_model),
        ContextualRelevancyMetric(threshold=METRIC_THRESHOLD, model=judge_model),
        AnswerRelevancyMetric(threshold=METRIC_THRESHOLD, model=judge_model),
        FaithfulnessMetric(threshold=METRIC_THRESHOLD, model=judge_model),
    ]

    test_cases = []
    for pair in pairs:
        session_id = f"evaluation_session_{uuid4()}"
        add_paper(docs, session_id)

        query = pair["input"] + " as per the report in knowledge base"
        answer, retrieval_context = run_rag_query(graph, query, session_id)
        test_cases.append(
            LLMTestCase(
                input=pair["input"],
                actual_output=answer,
                expected_output=pair["expected_output"],
                retrieval_context=retrieval_context,
            )
        )

    results = evaluate(
        test_cases,
        metrics,
        async_config=AsyncConfig(max_concurrent=2, throttle_value=5),
    )

    summary = []
    for test_result in results.test_results:
        summary.append({
            "input": test_result.input,
            "actual_output": test_result.actual_output,
            "success": test_result.success,
            "metrics": [
                {
                    "name": metric.name,
                    "score": metric.score,
                    "passed": metric.success,
                    "reason": metric.reason,
                }
                for metric in test_result.metrics_data
            ],
        })

    results_path = Path("eval_results.json")
    results_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"\\nResults saved to {results_path}.")


if __name__ == "__main__":
    main()
