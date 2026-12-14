"""FastAPI application: JSON API plus the single-page UI (served from package static files, no CDN)."""
from __future__ import annotations

import json
import logging
import os
import threading
from collections import Counter
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path
from typing import Literal, Optional

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi import Path as PathParam
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator

from . import __version__
from .engine import SYSTEM_LABEL, SupportDeskEngine
from .retrieval import EmbeddingUnavailable
from .text import clean_question

log = logging.getLogger("supportdesk.api")

ROOT = Path(__file__).resolve().parents[2]
STATIC_DIR = Path(__file__).resolve().parent / "static"
METRICS_PATH = ROOT / "reports" / "metrics.json"
MAX_QUESTION_CHARS = 500  # after cleaning (what the engine actually searches)
MAX_RAW_QUESTION_CHARS = 4000  # hard cap on the raw field, checked before any processing
UI_HEADERS = {
    # the page is self-contained: inline script and style, no other origin is ever needed
    "Content-Security-Policy": "default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; "
                               "img-src 'self' data:; object-src 'none'; base-uri 'none'; frame-ancestors 'none'",
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
}

app = FastAPI(
    title="Evidence Support Desk",
    version=__version__,
    description="Extractive, citation-first answers from current policy text. " + SYSTEM_LABEL,
)



@app.exception_handler(Exception)
async def _unexpected_error(request: Request, exc: Exception) -> JSONResponse:
    """Last-resort handler: log the traceback on the server, never send internals to the client."""
    log.exception("unhandled error on %s %s", request.method, request.url.path, exc_info=exc)
    return JSONResponse(status_code=500, content={"detail": "internal error; the request was not processed"})


_stats_lock = threading.Lock()
_stats: Counter = Counter()
_latency_ms: list[float] = []


@lru_cache(maxsize=1)
def get_engine() -> SupportDeskEngine:
    return SupportDeskEngine(enable_embeddings=os.environ.get("SUPPORTDESK_DISABLE_EMBEDDINGS") != "1")


class AskRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: str = Field(..., max_length=MAX_RAW_QUESTION_CHARS, description="The support agent's question (3-500 characters after cleaning)",
                          examples=["How long is the refund window?"])
    top_k: int = Field(5, ge=1, le=10, description="How many evidence sections to return")
    system: Optional[str] = Field(None, max_length=40, description="Retrieval system; omit to use the selected default")
    region: Optional[Literal["GLOBAL", "EU"]] = Field(None, description="Customer region; omit to detect it from the question")
    include_filtered: bool = Field(True, description="Also return retired / draft / conflicting versions that were filtered out")

    @field_validator("question")
    @classmethod
    def _question_ok(cls, v: str) -> str:
        v = clean_question(v)  # NFKC, control / invisible characters removed, whitespace collapsed
        if len(v) < 3:
            raise ValueError("question must contain at least 3 characters")
        if len(v) > MAX_QUESTION_CHARS:
            raise ValueError(f"question must be at most {MAX_QUESTION_CHARS} characters")
        if not any(ch.isalnum() for ch in v):
            raise ValueError("question must contain letters or digits")
        return v


@app.get("/health", tags=["service"])
def health() -> dict:
    eng = get_engine()
    return {
        "status": "ok",
        "version": __version__,
        "default_system": eng.default_system,
        "spelling_normalisation": eng.spelling_enabled,
        "systems_available": eng.available_systems(),
        "config": eng.config_source,
        "corpus": eng.summary,
        "answering": SYSTEM_LABEL,
    }


@app.get("/systems", tags=["service"])
def systems() -> dict:
    eng = get_engine()
    available = set(eng.available_systems())
    return {
        "default": eng.default_system,
        "systems": [
            {"name": n, "description": s.description, "available": n in available, "fusion": s.fusion,
             "weights": s.weights, "thresholds": asdict(eng.thresholds[n])}
            for n, s in eng.systems.items()
        ],
    }


@app.post("/ask", tags=["answering"])
def ask(req: AskRequest) -> dict:
    eng = get_engine()
    if req.system is not None and req.system not in eng.systems:
        raise HTTPException(status_code=422, detail=f"unknown system {req.system!r}; choose one of {sorted(eng.systems)}")
    try:
        result = eng.ask(req.question, top_k=req.top_k, system=req.system, region=req.region,
                         include_filtered=req.include_filtered)
    except EmbeddingUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    with _stats_lock:
        _stats["requests"] += 1
        _stats[f"outcome_{result['outcome']}"] += 1
        _latency_ms.append(result["latency_ms"])
        del _latency_ms[:-500]
    return result


@app.get("/policies", tags=["policies"])
def policies(
    topic: Optional[str] = Query(None, max_length=40, description="Filter by topic, e.g. billing"),
    current_only: bool = Query(False, description="Only policies that have a current authoritative version"),
) -> dict:
    items = get_engine().list_policies()
    if topic:
        items = [p for p in items if p["topic"] == topic]
    if current_only:
        items = [p for p in items if p["has_current"]]
    return {"count": len(items), "policies": items}


@app.get("/policies/{policy_id}", tags=["policies"])
def policy(policy_id: str = PathParam(..., max_length=40, description="Policy ID, e.g. POL-BILL-001 (case-insensitive)")) -> dict:
    found = get_engine().get_policy(policy_id.upper())
    if found is None:
        raise HTTPException(status_code=404, detail=f"policy {policy_id!r} not found")
    return found


@app.get("/metrics", tags=["service"])
def metrics() -> dict:
    """Offline evaluation results (from reports/metrics.json) and simple runtime counters."""
    evaluation = None
    if METRICS_PATH.exists():
        evaluation = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
        for entry in evaluation.get("systems", {}).values():  # per-question records are large; keep errors only
            entry.pop("dev_records", None)
            entry.pop("test_records", None)
    with _stats_lock:
        lat = sorted(_latency_ms)
        runtime = dict(_stats)
        runtime["latency_ms_p50"] = lat[len(lat) // 2] if lat else None
        runtime["latency_ms_max"] = lat[-1] if lat else None
    return {"evaluation_available": evaluation is not None, "evaluation": evaluation, "runtime": runtime}


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html", media_type="text/html", headers=UI_HEADERS)
