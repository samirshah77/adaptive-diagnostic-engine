"""
Adaptive Diagnostic Engine — FastAPI Application Entry Point.

Architecture decisions documented here for code reviewers:

1. Lifespan context manager (not deprecated @app.on_event)
   — Ensures DB connection and index creation on startup,
     clean disconnect on shutdown.

2. Structured logging via loguru
   — JSON in production, coloured text in debug mode.
   — All uvicorn/motor logs intercepted and unified.

3. CORS configured for development — tighten origins in production.

4. /health and /readiness endpoints for container orchestration.
   — /health: process is alive
   — /readiness: process is alive AND DB is reachable
"""
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import time

from app.core.config import settings
from app.core.database import connect_db, disconnect_db, get_db
from app.core.logging import configure_logging
from app.routes import sessions, questions

configure_logging()

from loguru import logger  # noqa: E402 — import after configure


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info(
        "Starting {name} v{version}",
        name=settings.APP_NAME,
        version=settings.APP_VERSION,
    )
    await connect_db()
    yield
    await disconnect_db()
    logger.info("Shutdown complete.")


app = FastAPI(
    title=settings.APP_NAME,
    description="""
## Adaptive Diagnostic Engine

A production-grade Computerised Adaptive Testing (CAT) system using:

- **3PL Item Response Theory** — accurate ability measurement
- **EAP Bayesian Estimation** — stable ability estimates from the first item
- **Maximum Fisher Information** item selection — optimal measurement efficiency
- **Content-Constrained MFI** — enforces content blueprint across topics
- **Sympson-Hetter Exposure Control** — prevents item over-exposure
- **Multi-criteria Stopping Rules** — SE threshold + ability stability + max items
- **Anthropic Claude** — personalised 3-step study plan generation

### Quick Start
1. `POST /api/v1/questions/seed` — seed the 30-item question bank
2. `POST /api/v1/sessions` — start an adaptive session
3. `GET  /api/v1/sessions/{id}/next-question` — get the next optimal question
4. `POST /api/v1/sessions/submit-answer` — submit your answer
5. Repeat 3–4 until `session_complete == true`
6. `POST /api/v1/sessions/{id}/generate-plan` — get your AI study plan
    """,
    version=settings.APP_VERSION,
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

# ── Middleware ─────────────────────────────────────────────────────────────

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],          # Tighten to specific origins in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def log_requests(request: Request, call_next):
    """Log every request with method, path, status, and latency."""
    start = time.perf_counter()
    response = await call_next(request)
    elapsed_ms = (time.perf_counter() - start) * 1000
    logger.info(
        "{method} {path} → {status} ({ms:.1f}ms)",
        method=request.method,
        path=request.url.path,
        status=response.status_code,
        ms=elapsed_ms,
    )
    return response


# ── Routers ────────────────────────────────────────────────────────────────

PREFIX = "/api/v1"
app.include_router(sessions.router, prefix=PREFIX)
app.include_router(questions.router, prefix=PREFIX)


# ── Health endpoints ───────────────────────────────────────────────────────

@app.get("/health", tags=["Ops"], summary="Liveness probe")
async def health():
    return {"status": "alive", "version": settings.APP_VERSION}


@app.get("/readiness", tags=["Ops"], summary="Readiness probe — checks DB connectivity")
async def readiness():
    try:
        db = get_db()
        await db.command("ping")
        return {"status": "ready", "db": "connected"}
    except Exception as e:
        return JSONResponse(
            status_code=503,
            content={"status": "not_ready", "db": "unreachable", "error": str(e)},
        )


@app.get("/", tags=["Ops"], include_in_schema=False)
async def root():
    return {
        "service": settings.APP_NAME,
        "version": settings.APP_VERSION,
        "docs": "/docs",
        "health": "/health",
    }
