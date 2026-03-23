"""
utils/regression.py — Optional ML-based weight optimisation for the ensemble model.

Purpose
-------
Instead of hand-tuning the four model weights (S2F, Production Cost, Metcalfe, Macro),
this module fits them automatically by minimising the mean squared log-error (MSLE)
between each model's historical price and the observed market price.

Algorithm
---------
  1. Load historical snapshot records (monthly, 2020-2025)
  2. Run all four sub-models on each record to get a 4-vector of model prices
  3. Fit a non-negative least-squares (NNLS) regression:
       market_price ≈ w1*p_s2f + w2*p_prod + w3*p_meta + w4*p_macro
  4. Normalise the weights to sum to 1.0
  5. Optionally apply Ridge / L2 regularisation for stability

The fitted weights can then be injected into the ensemble via config.yaml or
passed directly to ``compute_intrinsic_value(weight_overrides=...)``.

Note: This is an *in-sample* fit to the historical data bundled with the project.
For production use, you should split into train/test sets and validate out-of-sample.

Dependencies
------------
  numpy, scipy, scikit-learn  (all in requirements.txt)
"""
from __future__ import annotations

import logging
from typing import Any

import numpy as np
from scipy.optimize import nnls
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from backend.models.stock_to_flow   import s2f_model_price
from backend.models.production_cost import production_cost_model_price
from backend.models.metcalfe        import metcalfe_model_price
from backend.models.macro_model     import macro_model_price
from backend.data.fetcher           import load_historical_data

logger = logging.getLogger(__name__)

MODEL_NAMES = ["stock_to_flow", "production_cost", "metcalfe", "macro"]


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _record_to_snapshot(record: dict[str, Any]) -> dict[str, Any]:
    """Convert a flat historical record to the nested snapshot format."""
    return {
        "market": {
            "market_price_usd": record.get("market_price", 0),
        },
        "onchain": {
            "hash_rate_eh_s":     record.get("hash_rate_eh_s", 200),
            "difficulty":         record.get("difficulty", 30e12),
            "total_mined_btc":    record.get("total_mined_btc", 18_000_000),
            "block_reward_btc":   record.get("block_reward_btc", 6.25),
            "blocks_per_day":     144,
            "tx_per_day":         record.get("tx_per_day", 300_000),
            "active_addresses":   record.get("active_addresses", 800_000),
            "avg_fee_usd":        2.0,
            "mempool_size_vbytes": 5_000_000,
            "fee_rate_sat_vb":    10.0,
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
            "node_count":     10_000,
            "channel_count":  40_000,
            "adoption_score": 0.30,
        },
    }


def _build_feature_matrix(records: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray]:
    """
    Run all four sub-models on each historical record.

    Returns
    -------
    X : (n_samples, 4) matrix of model-implied prices
    y : (n_samples,)   vector of observed market prices
    """
    n = len(records)
    X = np.zeros((n, 4))
    y = np.zeros(n)

    for i, record in enumerate(records):
        snap = _record_to_snapshot(record)

        prices = [
            s2f_model_price(snap)["model_price"],
            production_cost_model_price(snap)["model_price"],
            metcalfe_model_price(snap)["model_price"],
            macro_model_price(snap)["model_price"],
        ]

        X[i] = prices
        y[i] = float(record.get("market_price", 0))

    logger.debug("Feature matrix X shape: %s", X.shape)
    return X, y


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def fit_nnls_weights(
    records: list[dict[str, Any]] | None = None,
) -> dict[str, float]:
    """
    Fit model weights using Non-Negative Least Squares (NNLS) regression.

    NNLS ensures all weights are ≥ 0, which is physically meaningful
    (negative weights would mean a higher sub-model price → lower intrinsic value).

    Parameters
    ----------
    records : Optional list of historical records.
              If None, loads from bundled sample data.

    Returns
    -------
    dict mapping model name → normalised weight (sums to 1.0)
    """
    if records is None:
        records = load_historical_data()

    if len(records) < 4:
        logger.warning("Too few records (%d) for robust regression; using equal weights", len(records))
        return {name: 0.25 for name in MODEL_NAMES}

    X, y = _build_feature_matrix(records)

    # NNLS: minimise ||Xw - y||² subject to w ≥ 0
    w_raw, residual = nnls(X, y)

    total  = w_raw.sum()
    if total <= 0:
        logger.warning("NNLS returned all-zero weights; falling back to equal")
        return {name: 0.25 for name in MODEL_NAMES}

    weights_norm = w_raw / total

    logger.info(
        "NNLS regression complete: residual=%.2f  weights=%s",
        residual,
        {name: round(float(w), 4) for name, w in zip(MODEL_NAMES, weights_norm)},
    )

    return {name: float(w) for name, w in zip(MODEL_NAMES, weights_norm)}


def fit_ridge_weights(
    records: list[dict[str, Any]] | None = None,
    alpha: float = 1.0,
    positive: bool = True,
) -> dict[str, float]:
    """
    Fit model weights using Ridge (L2-regularised) regression.

    Ridge adds a penalty on large weight magnitudes, producing more stable
    estimates when models are correlated.  We constrain weights to be positive
    by clipping negative values to zero before normalisation.

    Parameters
    ----------
    records  : Optional list of historical records
    alpha    : L2 regularisation strength (larger = more shrinkage toward equal weights)
    positive : If True, clip negative coefficients to 0 before normalising

    Returns
    -------
    dict mapping model name → normalised weight
    """
    if records is None:
        records = load_historical_data()

    if len(records) < 4:
        return {name: 0.25 for name in MODEL_NAMES}

    X, y = _build_feature_matrix(records)

    # Ridge regression (fit_intercept=False: intercept is implicit in the model prices)
    ridge = Ridge(alpha=alpha, fit_intercept=False, positive=positive)
    ridge.fit(X, y)

    coefs = ridge.coef_

    if positive:
        coefs = np.clip(coefs, 0, None)

    total = coefs.sum()
    if total <= 0:
        return {name: 0.25 for name in MODEL_NAMES}

    weights_norm = coefs / total

    logger.info(
        "Ridge regression complete: alpha=%.2f  weights=%s",
        alpha,
        {name: round(float(w), 4) for name, w in zip(MODEL_NAMES, weights_norm)},
    )

    return {name: float(w) for name, w in zip(MODEL_NAMES, weights_norm)}


def evaluate_weights(
    weights: dict[str, float],
    records: list[dict[str, Any]] | None = None,
) -> dict[str, float]:
    """
    Evaluate a weight set against historical data and return error metrics.

    Parameters
    ----------
    weights : Model name → weight dict (will be normalised internally)
    records : Optional historical records

    Returns
    -------
    dict with keys:
        mae_pct    : Mean absolute error (%) vs market price
        rmse_pct   : Root-mean-square error (%) vs market price
        r2         : R-squared coefficient of determination
        n_samples  : Number of data points used
    """
    if records is None:
        records = load_historical_data()

    from backend.models.ensemble import compute_intrinsic_value

    y_true, y_pred = [], []
    for record in records:
        snap = _record_to_snapshot(record)
        result = compute_intrinsic_value(snap, weight_overrides=weights)
        mp = float(record.get("market_price", 0))
        if mp > 0:
            y_true.append(mp)
            y_pred.append(result["intrinsic_price"])

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    errors_pct = np.abs(y_true - y_pred) / y_true * 100
    mae_pct    = float(np.mean(errors_pct))
    rmse_pct   = float(np.sqrt(np.mean(((y_true - y_pred) / y_true * 100) ** 2)))

    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    r2     = float(1 - ss_res / ss_tot) if ss_tot > 0 else 0.0

    return {
        "mae_pct":   round(mae_pct,  2),
        "rmse_pct":  round(rmse_pct, 2),
        "r2":        round(r2, 4),
        "n_samples": len(y_true),
    }


def auto_tune(method: str = "nnls") -> dict[str, Any]:
    """
    Convenience function: fit weights + evaluate in one call.

    Parameters
    ----------
    method : "nnls" (default) or "ridge"

    Returns
    -------
    dict with keys:
        weights      : Optimised weight dict
        metrics      : Error metrics from evaluate_weights
        method       : Which method was used
    """
    records = load_historical_data()

    if method == "ridge":
        weights = fit_ridge_weights(records)
    else:
        weights = fit_nnls_weights(records)

    metrics = evaluate_weights(weights, records)

    # Compare against equal-weight baseline
    equal_weights = {name: 0.25 for name in MODEL_NAMES}
    baseline_metrics = evaluate_weights(equal_weights, records)

    return {
        "method":          method,
        "weights":         {k: round(v, 4) for k, v in weights.items()},
        "metrics":         metrics,
        "baseline_metrics": baseline_metrics,
        "improvement_mae_pct": round(baseline_metrics["mae_pct"] - metrics["mae_pct"], 2),
    }


# ---------------------------------------------------------------------------
# CLI usage
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import json, sys
    from rich.console import Console
    from rich.table   import Table

    console = Console()
    method  = sys.argv[1] if len(sys.argv) > 1 else "nnls"

    console.print(f"\n[bold yellow]Bitcoin IV Engine — Weight Auto-Tuner[/bold yellow]")
    console.print(f"Method: [cyan]{method}[/cyan]\n")

    result = auto_tune(method=method)

    # Weight table
    t = Table(title="Optimised Weights", show_header=True)
    t.add_column("Model",  style="cyan")
    t.add_column("Weight", style="yellow", justify="right")
    t.add_column("Pct",    justify="right")
    for name, w in result["weights"].items():
        t.add_row(name, f"{w:.4f}", f"{w*100:.1f}%")
    console.print(t)

    # Metrics table
    m  = result["metrics"]
    bm = result["baseline_metrics"]
    t2 = Table(title="Evaluation vs Historical Data")
    t2.add_column("Metric",   style="cyan")
    t2.add_column("Optimised", style="green", justify="right")
    t2.add_column("Baseline (equal)", style="dim", justify="right")
    t2.add_row("MAE %",  f"{m['mae_pct']:.2f}%",  f"{bm['mae_pct']:.2f}%")
    t2.add_row("RMSE %", f"{m['rmse_pct']:.2f}%", f"{bm['rmse_pct']:.2f}%")
    t2.add_row("R²",     f"{m['r2']:.4f}",         f"{bm['r2']:.4f}")
    t2.add_row("N",      str(m['n_samples']),       str(bm['n_samples']))
    console.print(t2)

    console.print(f"\nMAE improvement vs equal weights: [bold green]+{result['improvement_mae_pct']:.2f}%[/bold green]\n")
    console.print("[dim]Paste weights into config.yaml → model.weights to use them.[/dim]")
    console.print(json.dumps(result["weights"], indent=2))
