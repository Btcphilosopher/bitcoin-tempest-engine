"""
api/routes.py — FastAPI route definitions for the Bitcoin IV Engine.

Endpoints
---------
GET  /                      → Redirect to /dashboard
GET  /health                → Service health + cache stats
GET  /api/intrinsic         → Primary intrinsic value estimate
GET  /api/history           → Time-series of past estimates
GET  /api/backtest          → Backtest engine vs historical prices
GET  /api/snapshot          → Raw data snapshot (debugging)
POST /api/cache/flush       → Flush in-memory cache
"""
from __future__ import annotations

import asyncio
import logging
import time
from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import RedirectResponse

from backend.api.schemas import (
    BacktestQueryParams,
    BacktestResponse,
    BacktestPoint,
    HealthResponse,
    HistoryPoint,
    HistoryResponse,
    IntrinsicQueryParams,
    IntrinsicValueResponse,
)
from backend.data.cache   import app_cache, TTL_MARKET, TTL_ONCHAIN, TTL_MACRO, TTL_INTRINSIC
from backend.data.fetcher import fetch_all, load_historical_data
from backend.models.ensemble import compute_intrinsic_value, get_price_history, backtest

logger = logging.getLogger(__name__)
router = APIRouter()

_START_TIME = time.monotonic()


# ---------------------------------------------------------------------------
# Dependency helpers
# ---------------------------------------------------------------------------

def _get_cfg(request: Request):
    """Extract AppConfig injected into app.state by main.py."""
    return getattr(request.app.state, "cfg", None)


async def _fetch_snapshot(refresh: bool = False) -> dict[str, Any]:
    """
    Return a fresh (or cached) full data snapshot.
    Uses separate TTLs per data category.
    """
    if refresh:
        app_cache.invalidate("snapshot_all")

    return await app_cache.get_or_fetch(
        "snapshot_all",
        fetch_all,
        ttl=min(TTL_MARKET, TTL_ONCHAIN),   # refresh as frequently as the fastest source
    )


# ---------------------------------------------------------------------------
# Root → dashboard redirect
# ---------------------------------------------------------------------------

@router.get("/", include_in_schema=False)
async def root_redirect():
    return RedirectResponse(url="/dashboard")


# ---------------------------------------------------------------------------
# Health
# ---------------------------------------------------------------------------

@router.get("/health", response_model=HealthResponse, tags=["meta"])
async def health_check(request: Request):
    """Service health check — returns uptime, cache stats, and configured sources."""
    uptime = time.monotonic() - _START_TIME
    return HealthResponse(
        uptime_s=round(uptime, 1),
        cache_stats=app_cache.stats(),
        data_sources=[
            "coingecko (market price)",
            "blockchain.info (on-chain)",
            "mempool.space (fees / mempool)",
            "FRED (macro — requires API key)",
            "1ML.com (Lightning Network)",
        ],
    )


# ---------------------------------------------------------------------------
# Primary intrinsic value endpoint
# ---------------------------------------------------------------------------

@router.get(
    "/api/intrinsic",
    response_model=IntrinsicValueResponse,
    tags=["engine"],
    summary="Compute Bitcoin intrinsic value",
    description="""
Returns the model-derived intrinsic value of Bitcoin along with market price,
under/over-valuation metrics, and confidence score.

### Query parameters

| Parameter | Description |
|-----------|-------------|
| `models`  | Which sub-models to include (repeat for multiple) |
| `w_stock_to_flow`, `w_production_cost`, `w_metcalfe`, `w_macro` | Custom weights |
| `refresh` | Force cache bypass |

### Interpretation of `undervalued`
- **Positive** → market price is *below* intrinsic → potential BUY signal
- **Negative** → market price is *above* intrinsic → potential SELL/risk signal
""",
)
async def get_intrinsic_value(
    request: Request,
    models: Annotated[
        list[str],
        Query(description="Sub-models to include"),
    ] = ["stock_to_flow", "production_cost", "metcalfe", "macro"],
    w_stock_to_flow:   float | None = Query(None, ge=0.0, le=1.0),
    w_production_cost: float | None = Query(None, ge=0.0, le=1.0),
    w_metcalfe:        float | None = Query(None, ge=0.0, le=1.0),
    w_macro:           float | None = Query(None, ge=0.0, le=1.0),
    refresh: bool = Query(False),
):
    cfg = _get_cfg(request)

    # Build query params object for weight resolution
    params = IntrinsicQueryParams(
        models=models,
        w_stock_to_flow=w_stock_to_flow,
        w_production_cost=w_production_cost,
        w_metcalfe=w_metcalfe,
        w_macro=w_macro,
        refresh=refresh,
    )
    weight_overrides = params.to_weight_overrides()

    # Fetch data snapshot (cached)
    try:
        snapshot = await _fetch_snapshot(refresh=refresh)
    except Exception as exc:
        logger.exception("Data fetch failed: %s", exc)
        raise HTTPException(status_code=502, detail=f"Data ingestion error: {exc}")

    # Cache the computed intrinsic value with a separate key that includes weights
    weights_key = "_".join(f"{k[:3]}{v:.2f}" for k, v in sorted(weight_overrides.items())) or "default"
    cache_key   = f"intrinsic_{weights_key}"

    if refresh:
        app_cache.invalidate(cache_key)

    async def _compute():
        # Run in thread executor to avoid blocking the event loop during computation
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(
            None,
            compute_intrinsic_value,
            snapshot,
            weight_overrides if weight_overrides else None,
            cfg,
        )

    result = await app_cache.get_or_fetch(cache_key, _compute, ttl=TTL_INTRINSIC)

    return IntrinsicValueResponse(**result)


# ---------------------------------------------------------------------------
# History endpoint
# ---------------------------------------------------------------------------

@router.get(
    "/api/history",
    response_model=HistoryResponse,
    tags=["engine"],
    summary="Time-series of intrinsic value estimates",
    description="Returns the in-memory ring buffer of past estimates (up to 500 records).",
)
async def get_history(
    limit: int = Query(100, ge=1, le=500, description="Max records to return"),
):
    history = get_price_history()
    sliced  = history[-limit:]
    return HistoryResponse(
        data=[HistoryPoint(**p) for p in sliced],
        count=len(sliced),
    )


# ---------------------------------------------------------------------------
# Backtesting endpoint
# ---------------------------------------------------------------------------

@router.get(
    "/api/backtest",
    response_model=BacktestResponse,
    tags=["engine"],
    summary="Backtest intrinsic model vs historical prices",
    description=(
        "Runs the ensemble model against the bundled monthly historical dataset "
        "(2020–2025) and returns per-period intrinsic vs market price."
    ),
)
async def get_backtest(
    request: Request,
    w_stock_to_flow:   float | None = Query(None, ge=0.0, le=1.0),
    w_production_cost: float | None = Query(None, ge=0.0, le=1.0),
    w_metcalfe:        float | None = Query(None, ge=0.0, le=1.0),
    w_macro:           float | None = Query(None, ge=0.0, le=1.0),
):
    cfg = _get_cfg(request)

    params = BacktestQueryParams(
        w_stock_to_flow=w_stock_to_flow,
        w_production_cost=w_production_cost,
        w_metcalfe=w_metcalfe,
        w_macro=w_macro,
    )
    weight_overrides = params.to_weight_overrides()

    historical = load_historical_data()
    if not historical:
        raise HTTPException(status_code=404, detail="Historical data not found")

    loop    = asyncio.get_event_loop()
    results = await loop.run_in_executor(
        None,
        backtest,
        historical,
        weight_overrides,
        cfg,
    )

    points = [
        BacktestPoint(
            date=r["date"],
            market_price=r["market_price"],
            intrinsic_price=r["intrinsic_price"],
            undervalued=r["undervalued"],
            confidence=r["confidence"],
            divergence_pct=r["divergence_pct"],
        )
        for r in results
    ]

    # Determine actual weights used from first result
    weights_used = results[0].get("weights_used", {}) if results else {}

    return BacktestResponse(
        data=points,
        count=len(points),
        weights_used=weights_used,
        period_start=historical[0].get("date", ""),
        period_end=historical[-1].get("date", ""),
    )


# ---------------------------------------------------------------------------
# Raw snapshot (debugging / transparency)
# ---------------------------------------------------------------------------

@router.get("/api/snapshot", tags=["meta"], summary="Raw data snapshot")
async def get_snapshot(
    refresh: bool = Query(False),
):
    """Returns the raw aggregated data snapshot used as model input."""
    try:
        snapshot = await _fetch_snapshot(refresh=refresh)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Data ingestion error: {exc}")
    return {"status": "ok", "data": snapshot}


# ---------------------------------------------------------------------------
# Cache management
# ---------------------------------------------------------------------------

@router.post("/api/cache/flush", tags=["meta"], summary="Flush in-memory cache")
async def flush_cache():
    """Force-invalidate all cached data. Next request will re-fetch everything."""
    removed = app_cache.invalidate_all()
    return {"status": "ok", "entries_removed": removed}
