"""
metrics.py
==========
FastAPI router for the GET /metrics endpoint.
"""

from fastapi import APIRouter
from app.services.evaluation_service import get_history, get_aggregate_metrics

router = APIRouter()


@router.get("/metrics")
def metrics():
    """
    Return aggregate metrics and run history.

    Response:
        {
            "aggregate": { total_runs, avg_latency_ms, total_cost, ... },
            "history": [ { query, react_answer, reflection_answer, metrics, ... }, ... ]
        }
    """
    return {
        "aggregate": get_aggregate_metrics(),
        "history": get_history(),
    }
