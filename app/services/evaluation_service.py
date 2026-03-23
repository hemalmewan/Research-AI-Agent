"""
evaluation_service.py
=====================
Thin wrapper around the agent_service metrics store.

Keeps a rolling in-memory history of research runs so the
/metrics endpoint can return aggregate statistics without
re-running queries.
"""

from typing import List, Dict, Any

_history: List[Dict[str, Any]] = []


def record_run(query: str, result: Dict[str, Any]) -> None:
    """Append a completed research result to the in-memory history."""
    _history.append({"query": query, **result})


def get_history() -> List[Dict[str, Any]]:
    """Return the full run history (newest last)."""
    return list(_history)


def get_aggregate_metrics() -> Dict[str, Any]:
    """
    Compute aggregate statistics over all recorded runs.

    Returns:
        dict with keys:
            total_runs, avg_latency_ms, total_cost,
            avg_react_overall, avg_reflection_overall, avg_improvement
    """
    if not _history:
        return {
            "total_runs": 0,
            "avg_latency_ms": 0,
            "total_cost": 0.0,
            "avg_react_overall": 0.0,
            "avg_reflection_overall": 0.0,
            "avg_improvement": 0.0,
        }

    total_runs = len(_history)
    avg_latency = sum(r.get("latency_ms", 0) for r in _history) / total_runs
    total_cost = sum(r.get("cost", 0.0) for r in _history)

    def _avg_overall(key: str) -> float:
        vals = [
            r.get("metrics", {}).get(key, {}).get("overall", 0.0)
            for r in _history
        ]
        return round(sum(vals) / len(vals), 2) if vals else 0.0

    def _avg_improvement() -> float:
        vals = [
            r.get("metrics", {}).get("improvement", {}).get("overall", 0.0)
            for r in _history
        ]
        return round(sum(vals) / len(vals), 2) if vals else 0.0

    return {
        "total_runs": total_runs,
        "avg_latency_ms": round(avg_latency),
        "total_cost": round(total_cost, 6),
        "avg_react_overall": _avg_overall("react_score"),
        "avg_reflection_overall": _avg_overall("reflection_score"),
        "avg_improvement": _avg_improvement(),
    }
