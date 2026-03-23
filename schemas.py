"""
api/schemas.py — Pydantic v2 request/response schemas for the IV Engine API.

All response models inherit from ``BaseResponse`` which injects a standard
``api_version`` and ``status`` field onto every response.
"""
from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator


# ---------------------------------------------------------------------------
# Base
# ---------------------------------------------------------------------------

class BaseResponse(BaseModel):
    status:      str = "ok"
    api_version: str = "1.0.0"


# ---------------------------------------------------------------------------
# Core intrinsic value response (the primary /api/intrinsic endpoint)
# ---------------------------------------------------------------------------

class AlertItem(BaseModel):
    type:    str
    level:   str
    message: str


class ModelBreakdownItem(BaseModel):
    price:    float = Field(description="Sub-model implied price (USD)")
    weight:   float = Field(description="Normalised weight in ensemble")
    weighted: float = Field(description="Weight × price contribution")
    # sub-model specific fields are passed through as extra
    model_config = {"extra": "allow"}


class IntrinsicValueResponse(BaseResponse):
    """
    Primary response returned by GET /api/intrinsic.

    Matches the specification in the README:
    {
        "market_price": float,
        "intrinsic_price": float,
        "undervalued": float,
        "confidence": float,
        "timestamp": ISO8601
    }
    plus extended diagnostic fields.
    """
    model_config = {"protected_namespaces": ()}

    market_price:    float = Field(description="Current BTC market price (USD)")
    intrinsic_price: float = Field(description="Model-derived intrinsic price (USD)")
    undervalued:     float = Field(
        description=(
            "Fractional undervaluation: positive means market is BELOW intrinsic "
            "(undervalued), negative means ABOVE (overvalued)."
        )
    )
    confidence:      float = Field(ge=0.0, le=1.0, description="Model agreement score [0,1]")
    timestamp:       str   = Field(description="ISO 8601 UTC timestamp")

    # Extended fields
    confidence_label:  str   | None = None
    divergence_pct:    float | None = None
    fee_pressure:      str   | None = None
    fee_rate_sat_vb:   float | None = None
    mempool_mb:        float | None = None
    alerts:            list[AlertItem] = Field(default_factory=list)
    model_breakdown:   dict[str, ModelBreakdownItem] = Field(default_factory=dict)
    weights_used:      dict[str, float]              = Field(default_factory=dict)
    inputs:            dict[str, Any]                = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# Historical time-series response
# ---------------------------------------------------------------------------

class HistoryPoint(BaseModel):
    timestamp:       str
    market_price:    float
    intrinsic_price: float
    confidence:      float
    divergence_pct:  float


class HistoryResponse(BaseResponse):
    data:  list[HistoryPoint]
    count: int


# ---------------------------------------------------------------------------
# Backtesting response
# ---------------------------------------------------------------------------

class BacktestPoint(BaseModel):
    date:            str
    market_price:    float
    intrinsic_price: float
    undervalued:     float
    confidence:      float
    divergence_pct:  float


class BacktestResponse(BaseResponse):
    data:          list[BacktestPoint]
    count:         int
    weights_used:  dict[str, float]
    period_start:  str
    period_end:    str


# ---------------------------------------------------------------------------
# Health check
# ---------------------------------------------------------------------------

class HealthResponse(BaseResponse):
    uptime_s:     float
    cache_stats:  dict[str, Any]
    data_sources: list[str]


# ---------------------------------------------------------------------------
# Request query parameter models
# ---------------------------------------------------------------------------

class IntrinsicQueryParams(BaseModel):
    """
    Optional query parameters for GET /api/intrinsic.

    Examples
    --------
    GET /api/intrinsic?model=stock_to_flow&model=metcalfe
    GET /api/intrinsic?w_stock_to_flow=0.5&w_production_cost=0.5
    GET /api/intrinsic?refresh=true
    """
    # Select which sub-models to include (defaults to all four)
    models: list[Literal[
        "stock_to_flow", "production_cost", "metcalfe", "macro"
    ]] = Field(
        default=["stock_to_flow", "production_cost", "metcalfe", "macro"],
        description="Sub-models to include in ensemble",
    )

    # Optional per-model weight overrides (0 = exclude)
    w_stock_to_flow:   float | None = Field(None, ge=0.0, le=1.0)
    w_production_cost: float | None = Field(None, ge=0.0, le=1.0)
    w_metcalfe:        float | None = Field(None, ge=0.0, le=1.0)
    w_macro:           float | None = Field(None, ge=0.0, le=1.0)

    # Force cache bypass
    refresh: bool = Field(False, description="Bypass cache and re-fetch all data")

    @model_validator(mode="after")
    def build_weight_overrides(self) -> "IntrinsicQueryParams":
        return self

    def to_weight_overrides(self) -> dict[str, float]:
        """Compile explicit weight overrides into a dict for the engine."""
        overrides: dict[str, float] = {}

        # Apply model inclusion (excluded models get weight 0)
        all_models = ["stock_to_flow", "production_cost", "metcalfe", "macro"]
        for m in all_models:
            if m not in self.models:
                overrides[m] = 0.0

        # Apply explicit weight overrides
        mapping = {
            "stock_to_flow":   self.w_stock_to_flow,
            "production_cost": self.w_production_cost,
            "metcalfe":        self.w_metcalfe,
            "macro":           self.w_macro,
        }
        for key, val in mapping.items():
            if val is not None:
                overrides[key] = val

        return overrides if overrides else {}


class BacktestQueryParams(BaseModel):
    """Query parameters for GET /api/backtest."""
    w_stock_to_flow:   float | None = Field(None, ge=0.0, le=1.0)
    w_production_cost: float | None = Field(None, ge=0.0, le=1.0)
    w_metcalfe:        float | None = Field(None, ge=0.0, le=1.0)
    w_macro:           float | None = Field(None, ge=0.0, le=1.0)

    def to_weight_overrides(self) -> dict[str, float] | None:
        mapping = {
            "stock_to_flow":   self.w_stock_to_flow,
            "production_cost": self.w_production_cost,
            "metcalfe":        self.w_metcalfe,
            "macro":           self.w_macro,
        }
        overrides = {k: v for k, v in mapping.items() if v is not None}
        return overrides if overrides else None
