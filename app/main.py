"""
main.py
=======
FastAPI application entry point for the Research AI Agent backend.

Run with:
    uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload

    (Execute from the project root directory.)
"""

import sys
from pathlib import Path
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

# Ensure project root modules (agents, utils, etc.) are importable
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from app.routes.research import router as research_router
from app.routes.metrics import router as metrics_router
from app.services.agent_service import _init_services


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Initialise heavy singletons (LLM, Qdrant, agents) once at startup
    _init_services()
    yield


app = FastAPI(
    title="Research AI Agent API",
    description="ReAct + Reflection agent with LLM evaluation",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(research_router)
app.include_router(metrics_router)


@app.get("/")
def root():
    return {"status": "ok", "message": "Research AI Agent API is running."}


@app.get("/health")
def health():
    return {"status": "healthy"}
