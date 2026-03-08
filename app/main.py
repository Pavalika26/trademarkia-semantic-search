"""
PART 4 — FastAPI Service
========================
Exposes three endpoints:

    POST   /query          → semantic search with cache
    GET    /cache/stats    → cache statistics
    DELETE /cache          → flush cache

Start with:
    uvicorn app.main:app --reload --port 8000

Then visit:  http://localhost:8000/docs   for interactive Swagger UI.
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from app.query_engine import QueryEngine

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s")
log = logging.getLogger(__name__)

# ── Pydantic Schemas ───────────────────────────────────────────────────────

class QueryRequest(BaseModel):
    query: str = Field(
        ...,
        min_length=3,
        max_length=500,
        description="Natural language search query",
        examples=["What are the arguments for gun control?"],
    )

class QueryResponse(BaseModel):
    query:            str
    cache_hit:        bool
    matched_query:    str | None   = None
    similarity_score: float | None = None
    result:           str
    dominant_cluster: int

class CacheStats(BaseModel):
    total_entries: int
    hit_count:     int
    miss_count:    int
    hit_rate:      float

class FlushResponse(BaseModel):
    message: str


# ── App lifecycle — load heavy models ONCE at startup ─────────────────────

# We store the engine in app.state so it's accessible in route handlers
# without globals.  FastAPI's lifespan pattern is the cleanest way to do this.

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Code before  yield → runs at startup (load models, open DB connections)
    Code after   yield → runs at shutdown (clean up resources)
    """
    log.info("🚀  Starting up — loading models and vector store …")
    app.state.engine = QueryEngine()
    log.info("✅  Ready to serve requests.")
    yield
    log.info("👋  Shutting down.")


app = FastAPI(
    title="Semantic Search API — Trademarkia Task",
    description=(
        "Semantic search over the 20 Newsgroups corpus with a cluster-aware "
        "semantic cache.  Built with SentenceTransformers + ChromaDB + FastAPI."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


# ══════════════════════════════════════════════════════════════════════════════
# ENDPOINTS
# ══════════════════════════════════════════════════════════════════════════════

@app.post(
    "/query",
    response_model=QueryResponse,
    summary="Semantic search with cache",
    description=(
        "Embeds the query, checks the semantic cache, and returns matching "
        "documents.  On a cache miss the result is computed and stored."
    ),
)
async def query(body: QueryRequest) -> QueryResponse:
    """
    Main search endpoint.

    Flow:
        1. Validate and receive query string
        2. Delegate to QueryEngine.process_query()
        3. Return structured response

    The engine handles embedding → cluster assignment → cache check → retrieval.
    """
    try:
        result = app.state.engine.process_query(body.query)
        return QueryResponse(**result)
    except Exception as exc:
        log.exception("Error processing query")
        raise HTTPException(status_code=500, detail=str(exc))


@app.get(
    "/cache/stats",
    response_model=CacheStats,
    summary="Cache statistics",
    description="Returns current cache state: entry count, hit/miss counts, and hit rate.",
)
async def cache_stats() -> CacheStats:
    """
    Exposes the live state of the semantic cache.

    hit_rate = hit_count / (hit_count + miss_count)
    Returns 0.0 if no queries have been made yet.
    """
    return CacheStats(**app.state.engine.cache.stats())


@app.delete(
    "/cache",
    response_model=FlushResponse,
    summary="Flush the cache",
    description="Clears all cache entries and resets hit/miss counters.",
)
async def flush_cache() -> FlushResponse:
    """
    Wipes the semantic cache entirely.

    Useful for:
    • Testing — start fresh between experiments
    • Stale data — if the underlying corpus changes, old cached results
      may no longer be valid
    """
    app.state.engine.cache.flush()
    log.info("Cache flushed via DELETE /cache")
    return FlushResponse(message="Cache flushed successfully. All stats reset.")


# ── Health check (bonus — good practice for production) ──────────────────

@app.get("/health", include_in_schema=False)
async def health():
    return {"status": "ok", "cache_entries": app.state.engine.cache.total_entries}
