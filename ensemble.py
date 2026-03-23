"""
models/ensemble.py — Ensemble combinator for the Bitcoin Intrinsic Value Engine.

This is the core "engine" that:
  1. Runs all four sub-models in parallel
  2. Applies configurable weights to produce a weighted-average intrinsic price
  3. Computes agreement metrics and a confidence score
  4. Optionally allows custom weight overrides via query parameter
  5. Detects under/over-valuation signals vs the live market price
  6. Persists a time-series of results for charting

Confidence score
----------------
The confidence score [0, 1] reflects how much the four sub-models agree with
each other.  When all models converge on a similar price, confidence is high;
when they diverge significantly, confidence is low.

    cv (coefficient of variation) = std(prices) / mean(prices)
    confidence = 1 - min(cv / 0.50, 1.0)

Divergence classification
--------------------------
    divergence = (market_price - intrinsic_price) / intrinsic_price
    > 0  → overvalued (market above intrinsic)
    < 0  → undervalued (market below intrinsic)
"""
from __future__ import annotations

import asyncio
import logging
import math
import statistics
from datetime import datetime, timezone
from typing import Any

from backend.models.stock_to_flow  import s2f_model_price
from backend.models.production_cost import production_cost_model_price
from backend.models.metcalfe       import metcalfe_model_price
from backend.models.macro_model    import macro_model_price

logger = logging.getLogger(__name__)

# Ring-buffer for time-series history (last 500 estimates)
_HISTORY_MAX = 500
_price_history: list[dict[str, Any]] = []


# ---------------------------------------------------------------------------
# Weight normalisation
# ---------------------------------------------------------------------------

def _normalise_weights(weights: dict[str, float]) -> dict[str, float]:
    """Ensure weights sum to 1.0, handling partial/custom override dicts."""
    total = sum(weights.values())
    if total <= 0:
        n = len(weights)
        return {k: 1.0 / n for k in weights}
    return {k: v / total for k, v in weights.items()}


# ---------------------------------------------------------------------------
# Confidence computation
# ---------------------------------------------------------------------------

def compute_confidence(prices: list[float], thresholds=None) -> tuple[float, str]:
    """
    Compute a [0,1] confidence score from cross-model price spread.

    Parameters
    ----------
    prices     : List of model-implied prices
    thresholds : ConfidenceConfig or None

    Returns
    -------
    (score: float, label: str)  e.g. (0.82, "High")
    """
    if len(prices) < 2:
        return (1.0, "High")

    mean_price = statistics.mean(prices)
    if mean_price <= 0:
        return (0.0, "Low")

    std_price = statistics.stdev(prices)
    cv        = std_price / mean_price           # coefficient of variation

    # cv of 0 → confidence 1.0; cv of 0.5+ → confidence 0.0
    score = max(0.0, 1.0 - cv / 0.50)

    # Label thresholds
    high_thresh   = 0.15
    medium_thresh = 0.30
    if thresholds is not None:
        high_thresh   = thresholds.high_agreement_threshold
        medium_thresh = thresholds.medium_agreement_threshold

    if cv <= high_thresh:
        label = "High"
    elif cv <= medium_thresh:
        label = "Medium"
    else:
        label = "Low"

    logger.debug(
        "Confidence: mean=$%.2f  std=$%.2f  CV=%.4f  score=%.4f  label=%s",
        mean_price, std_price, cv, score, label,
    )
    return (round(score, 4), label)


# ---------------------------------------------------------------------------
# Alert generation
# ---------------------------------------------------------------------------

def _generate_alerts(
    divergence: float,
    confidence_label: str,
    cfg_alerts=None,
) -> list[dict[str, str]]:
    """Generate human-readable alert messages based on divergence."""
    alerts: list[dict[str, str]] = []

    under_thresh = -0.20
    over_thresh  =  0.30
    if cfg_alerts is not None:
        under_thresh = cfg_alerts.undervaluation_threshold
        over_thresh  = cfg_alerts.overvaluation_threshold

    if divergence <= under_thresh:
        alerts.append({
            "type":    "UNDERVALUED",
            "level":   "BULLISH",
            "message": (
                f"Market is {abs(divergence)*100:.1f}% below intrinsic value — "
                "historically a strong accumulation zone."
            ),
        })
    elif divergence >= over_thresh:
        alerts.append({
            "type":    "OVERVALUED",
            "level":   "BEARISH",
            "message": (
                f"Market is {divergence*100:.1f}% above intrinsic value — "
                "consider risk management."
            ),
        })

    if confidence_label == "Low":
        alerts.append({
            "type":    "LOW_CONFIDENCE",
            "level":   "NEUTRAL",
            "message": "Model signals diverge significantly; treat estimate with caution.",
        })

    return alerts


# ---------------------------------------------------------------------------
# Main engine entry point
# ---------------------------------------------------------------------------

def compute_intrinsic_value(
    snapshot: dict[str, Any],
    weight_overrides: dict[str, float] | None = None,
    cfg=None,
) -> dict[str, Any]:
    """
    Synchronous ensemble computation (called from async routes via run_in_executor
    or directly in tests).

    Parameters
    ----------
    snapshot         : Combined data from ``fetcher.fetch_all()``
    weight_overrides : Optional dict mapping model name → weight (will be normalised)
    cfg              : AppConfig object (from config.py)

    Returns
    -------
    dict — the full intrinsic value result payload
    """
    # ---- Config resolution ----
    cfg_model   = cfg.model   if cfg else None
    cfg_alerts  = cfg.alerts  if cfg else None

    # Default weights from config
    if cfg_model:
        base_weights = {
            "stock_to_flow":   cfg_model.weights.stock_to_flow,
            "production_cost": cfg_model.weights.production_cost,
            "metcalfe":        cfg_model.weights.metcalfe,
            "macro":           cfg_model.weights.macro,
        }
    else:
        base_weights = {
            "stock_to_flow":   0.25,
            "production_cost": 0.30,
            "metcalfe":        0.25,
            "macro":           0.20,
        }

    if weight_overrides:
        # Only override keys that exist in base_weights
        for k, v in weight_overrides.items():
            if k in base_weights:
                base_weights[k] = max(0.0, float(v))

    weights = _normalise_weights(base_weights)

    # ---- Run sub-models ----
    cfg_s2f  = cfg_model.s2f         if cfg_model else None
    cfg_prod = cfg_model.production   if cfg_model else None
    cfg_meta = cfg_model.metcalfe     if cfg_model else None
    cfg_mac  = cfg_model.macro        if cfg_model else None
    cfg_conf = cfg_model.confidence   if cfg_model else None

    s2f_result  = s2f_model_price(snapshot,  cfg_s2f)
    prod_result = production_cost_model_price(snapshot, cfg_prod)
    meta_result = metcalfe_model_price(snapshot, cfg_meta)
    macro_result= macro_model_price(snapshot,  cfg_mac)

    model_results = {
        "stock_to_flow":   s2f_result,
        "production_cost": prod_result,
        "metcalfe":        meta_result,
        "macro":           macro_result,
    }

    # ---- Weighted average ----
    intrinsic_price = sum(
        weights[name] * res["model_price"]
        for name, res in model_results.items()
    )

    # ---- Market price + divergence ----
    market_price = float(snapshot.get("market", {}).get("market_price_usd", 0.0))
    if intrinsic_price > 0 and market_price > 0:
        divergence   = (market_price - intrinsic_price) / intrinsic_price
        undervalued  = -divergence  # positive = market below intrinsic = undervalued
    else:
        divergence  = 0.0
        undervalued = 0.0

    # ---- Confidence ----
    all_prices = [res["model_price"] for res in model_results.values()]
    confidence_score, confidence_label = compute_confidence(all_prices, cfg_conf)

    # ---- Alerts ----
    alerts = _generate_alerts(divergence, confidence_label, cfg_alerts)

    # ---- Fee pressure signal ----
    fee_rate_sat_vb = float(snapshot.get("onchain", {}).get("fee_rate_sat_vb", 12.0))
    mempool_mb      = snapshot.get("onchain", {}).get("mempool_size_vbytes", 8_500_000) / 1e6
    fee_signal      = "high" if fee_rate_sat_vb > 50 else ("medium" if fee_rate_sat_vb > 15 else "low")

    timestamp = datetime.now(timezone.utc).isoformat()

    result: dict[str, Any] = {
        # Core fields (the public API response)
        "market_price":   round(market_price, 2),
        "intrinsic_price": round(intrinsic_price, 2),
        "undervalued":    round(undervalued, 6),
        "confidence":     confidence_score,
        "timestamp":      timestamp,

        # Extended diagnostics
        "confidence_label":  confidence_label,
        "divergence_pct":    round(divergence * 100, 2),
        "fee_pressure":      fee_signal,
        "fee_rate_sat_vb":   fee_rate_sat_vb,
        "mempool_mb":        round(mempool_mb, 2),
        "alerts":            alerts,

        # Per-model breakdown
        "model_breakdown": {
            name: {
                "price":    round(res["model_price"], 2),
                "weight":   round(weights[name], 4),
                "weighted": round(weights[name] * res["model_price"], 2),
                **{k: v for k, v in res.items() if k not in ("model_price", "model_name")},
            }
            for name, res in model_results.items()
        },
        "weights_used": {k: round(v, 4) for k, v in weights.items()},

        # Input snapshot summary
        "inputs": {
            "hash_rate_eh_s":     snapshot.get("onchain", {}).get("hash_rate_eh_s"),
            "difficulty":         snapshot.get("onchain", {}).get("difficulty"),
            "total_mined_btc":    snapshot.get("onchain", {}).get("total_mined_btc"),
            "block_reward_btc":   snapshot.get("onchain", {}).get("block_reward_btc"),
            "active_addresses":   snapshot.get("onchain", {}).get("active_addresses"),
            "gold_price_usd":     snapshot.get("macro",   {}).get("gold_price_usd"),
            "fed_funds_rate_pct": snapshot.get("macro",   {}).get("fed_funds_rate_pct"),
            "m2_usd_trillions":   snapshot.get("macro",   {}).get("m2_usd_trillions"),
        },
    }

    # ---- Persist to ring-buffer history ----
    _record_history(result)

    return result


# ---------------------------------------------------------------------------
# Historical helpers
# ---------------------------------------------------------------------------

def _record_history(result: dict[str, Any]) -> None:
    """Append to the in-memory time-series ring buffer."""
    _price_history.append({
        "timestamp":       result["timestamp"],
        "market_price":    result["market_price"],
        "intrinsic_price": result["intrinsic_price"],
        "confidence":      result["confidence"],
        "divergence_pct":  result["divergence_pct"],
    })
    # Trim to max size
    while len(_price_history) > _HISTORY_MAX:
        _price_history.pop(0)


def get_price_history() -> list[dict[str, Any]]:
    """Return the in-memory time-series (used by /api/history endpoint)."""
    return list(_price_history)


# ---------------------------------------------------------------------------
# Backtesting
# ---------------------------------------------------------------------------

def backtest(
    historical_records: list[dict[str, Any]],
    weight_overrides: dict[str, float] | None = None,
    cfg=None,
) -> list[dict[str, Any]]:
    """
    Run the ensemble model against each historical snapshot.

    Parameters
    ----------
    historical_records : List of historical data dicts (from load_historical_data())
    weight_overrides   : Optional weight overrides
    cfg                : AppConfig

    Returns
    -------
    List of result dicts, one per historical record
    """
    results = []
    for record in historical_records:
        # Convert historical flat record into the snapshot structure expected by models
        snapshot = {
            "market": {
                "market_price_usd": record.get("market_price", 0),
            },
            "onchain": {
                "hash_rate_eh_s":   record.get("hash_rate_eh_s", 200),
                "difficulty":       record.get("difficulty", 30e12),
                "total_mined_btc":  record.get("total_mined_btc", 18_000_000),
                "block_reward_btc": record.get("block_reward_btc", 6.25),
                "blocks_per_day":   144,
                "tx_per_day":       record.get("tx_per_day", 300_000),
                "active_addresses": record.get("active_addresses", 800_000),
                "avg_fee_usd":      2.0,
                "mempool_size_vbytes": 5_000_000,
                "fee_rate_sat_vb":  10.0,
            },
            "macro": {
                "gold_price_usd":     record.get("gold_price", 1800),
                "us_cpi_yoy_pct":     record.get("cpi_yoy", 3.0),
                "real_yield_10y_pct": max(record.get("fed_rate", 2.0) - record.get("cpi_yoy", 3.0), -2.0),
                "m2_usd_trillions":   record.get("m2_usd_trillions", 18.0),
                "m2_growth_yoy_pct":  5.0,
                "dxy_index":          record.get("dxy", 100.0),
                "fed_funds_rate_pct": record.get("fed_rate", 2.0),
            },
            "lightning": {
                "node_count":    10_000,
                "channel_count": 40_000,
                "adoption_score": 0.3,
            },
        }

        result = compute_intrinsic_value(snapshot, weight_overrides=weight_overrides, cfg=cfg)
        result["date"]         = record.get("date", "")
        result["market_price"] = record.get("market_price", 0)
        results.append(result)

    return results
