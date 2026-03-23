"""
research.py
===========
FastAPI router for the POST /research endpoint.
"""

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from app.services.agent_service import run_research
from app.services.evaluation_service import record_run

router = APIRouter()


class ResearchRequest(BaseModel):
    query: str


@router.post("/research")
def research(request: ResearchRequest):
    """
    Run the full ReAct -> Reflection -> Evaluation pipeline.

    Request body:
        { "query": "..." }

    Response:
        {
            "react_answer": "...",
            "reflection_answer": "...",
            "metrics": {
                "react_score": {...},
                "reflection_score": {...},
                "improvement": {...}
            },
            "latency_ms": 1200,
            "cost": 0.023,
            "sources": [...],
            "steps": [...]
        }
    """
    if not request.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty.")

    try:
        result = run_research(request.query)
        record_run(query=request.query, result=result)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
