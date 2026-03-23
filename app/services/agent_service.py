"""
agent_service.py
================
Singleton service that initialises and orchestrates the ReAct agent,
Reflection agent, and LLM Evaluator for the FastAPI backend.

Exposes one public function:
    run_research(query) -> dict
        Runs ReAct -> Reflection -> Evaluation pipeline and returns a
        response dict matching the /research endpoint schema.
"""

import time
import sys
from pathlib import Path

# Ensure the project root is on sys.path so the existing modules resolve.
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from utils import get_config, llm_access_provider
from rag_retrievel import ResearchAIAssistant
from tools import get_web_search_tool
from agents import ReactAgent, ReflectionAgent
from evaluation import LLMEvaluator

# ---------------------------------------------------------------------------
# Singletons — initialised once at import time (FastAPI lifespan)
# ---------------------------------------------------------------------------
_llm = None
_retriever = None
_web_search = None
_react_agent = None
_reflection_agent = None
_evaluator = None


def _init_services() -> None:
    global _llm, _retriever, _web_search, _react_agent, _reflection_agent, _evaluator

    if _llm is not None:
        return  # already initialised

    _llm = llm_access_provider()

    _PROJECT_DOCS = _PROJECT_ROOT / "data"
    _retriever = ResearchAIAssistant(docs_directory=str(_PROJECT_DOCS))

    # Index documents if not yet indexed
    if not _retriever.is_indexed:
        _retriever._index_documents()

    _web_search = get_web_search_tool()
    _react_agent = ReactAgent(llm=_llm, retriever=_retriever, web_search=_web_search, max_iteration=5)
    _reflection_agent = ReflectionAgent(llm=_llm, max_iterations=1)
    _evaluator = LLMEvaluator(llm=_llm)


def run_research(query: str) -> dict:
    """
    Execute the full research pipeline for a query.

    Pipeline:
        1. ReAct agent  — retrieval + web search -> initial answer
        2. Reflection agent — critique + revise  -> improved answer
        3. LLM Evaluator — score both answers   -> metrics

    Returns:
        dict with keys: react_answer, reflection_answer, metrics,
                        latency_ms, cost, sources, steps
    """
    _init_services()

    start = time.time()
    total_cost = 0.0

    # --- Step 1: ReAct ---
    react_result = _react_agent.run(query=query, verbose=False)
    react_answer = react_result["answer"]
    total_cost += react_result.get("total_cost", 0.0)

    # --- Step 2: Reflection ---
    reflection_result = _reflection_agent.run(
        query=query,
        initial_answer=react_answer,
        verbose=False,
    )
    reflection_answer = reflection_result["final_answer"]
    total_cost += reflection_result.get("total_cost", 0.0)

    # --- Step 3: Evaluation ---
    metrics = _evaluator.compare_answers(
        query=query,
        react_answer=react_answer,
        reflection_answer=reflection_answer,
    )

    latency_ms = int((time.time() - start) * 1000)

    return {
        "react_answer": react_answer,
        "reflection_answer": reflection_answer,
        "metrics": {
            "react_score": metrics["react_score"],
            "reflection_score": metrics["reflection_score"],
            "improvement": metrics["improvement"],
        },
        "latency_ms": latency_ms,
        "cost": round(total_cost, 6),
        "sources": react_result.get("sources", []),
        "steps": react_result.get("steps", []),
    }
