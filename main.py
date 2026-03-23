"""
main.py — FastAPI application entry point for the Bitcoin IV Engine.

Run with:
    uvicorn backend.main:app --reload --port 8000

Or via the CLI helper:
    python -m backend.main
"""
from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path

import structlog
import uvicorn
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from backend.api.routes import router
from backend.config import cfg

# ---------------------------------------------------------------------------
# Structured logging setup
# ---------------------------------------------------------------------------

def _configure_logging() -> None:
    log_level = getattr(logging, cfg.app.log_level.upper(), logging.INFO)

    structlog.configure(
        wrapper_class=structlog.make_filtering_bound_logger(log_level),
        logger_factory=structlog.PrintLoggerFactory(),
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.TimeStamper(fmt="iso"),
            structlog.dev.ConsoleRenderer(colors=True),
        ],
    )
    # Also configure stdlib logging so third-party libraries use it
    logging.basicConfig(
        level=log_level,
        format="%(asctime)s %(levelname)s %(name)s — %(message)s",
    )


# ---------------------------------------------------------------------------
# Lifespan (startup / shutdown hooks)
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup and shutdown lifecycle management."""
    _configure_logging()
    log = structlog.get_logger()

    log.info(
        "Bitcoin IV Engine starting",
        version=cfg.app.version,
        host=cfg.app.host,
        port=cfg.app.port,
    )

    # Inject config into app state so routes can access it
    app.state.cfg        = cfg
    app.state.start_time = time.monotonic()

    log.info("Model weights configured", **{
        f"w_{k}": v for k, v in {
            "stock_to_flow":   cfg.model.weights.stock_to_flow,
            "production_cost": cfg.model.weights.production_cost,
            "metcalfe":        cfg.model.weights.metcalfe,
            "macro":           cfg.model.weights.macro,
        }.items()
    })

    yield  # ← application runs here

    log.info("Bitcoin IV Engine shutting down")


# ---------------------------------------------------------------------------
# FastAPI app factory
# ---------------------------------------------------------------------------

def create_app() -> FastAPI:
    app = FastAPI(
        title=cfg.app.name,
        version=cfg.app.version,
        description="""
## Bitcoin Intrinsic Value Engine

A trustless, model-driven engine that derives Bitcoin's "true value" from
network fundamentals — independent of exchange prices.

### Models included
| Model | Description |
|-------|-------------|
| **Stock-to-Flow** | Scarcity-based valuation (PlanB methodology) |
| **Production Cost** | Energy / mining thermodynamic floor |
| **Metcalfe's Law** | Network effect valuation from active addresses |
| **Macro** | Gold-parity + M2 expansion monetary model |

### Quick start
1. `GET /api/intrinsic` — current intrinsic value estimate
2. `GET /api/backtest` — historical model performance
3. `GET /dashboard` — interactive web dashboard
""",
        docs_url="/docs",
        redoc_url="/redoc",
        lifespan=lifespan,
    )

    # ---- CORS ----
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],   # tighten in production
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # ---- Request timing middleware ----
    @app.middleware("http")
    async def add_process_time_header(request: Request, call_next):
        t0       = time.monotonic()
        response = await call_next(request)
        elapsed  = (time.monotonic() - t0) * 1000
        response.headers["X-Process-Time-Ms"] = f"{elapsed:.2f}"
        return response

    # ---- Routes ----
    app.include_router(router)

    # ---- Dashboard static file ----
    dashboard_path = Path(__file__).parent.parent / "frontend" / "index.html"

    @app.get("/dashboard", include_in_schema=False)
    async def serve_dashboard():
        if dashboard_path.exists():
            return FileResponse(str(dashboard_path), media_type="text/html")
        return JSONResponse(
            {"error": "Dashboard not found — run from project root"},
            status_code=404,
        )

    # ---- Global error handler ----
    @app.exception_handler(Exception)
    async def global_exception_handler(request: Request, exc: Exception):
        logging.getLogger(__name__).exception("Unhandled exception: %s", exc)
        return JSONResponse(
            status_code=500,
            content={
                "status": "error",
                "detail": str(exc),
                "path":   str(request.url),
            },
        )

    return app


app = create_app()


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    uvicorn.run(
        "backend.main:app",
        host=cfg.app.host,
        port=cfg.app.port,
        reload=cfg.app.debug,
        log_level=cfg.app.log_level.lower(),
    )
