"""
models/stock_to_flow.py — Bitcoin Stock-to-Flow valuation model.

Background
----------
The Stock-to-Flow (S2F) model, popularised by PlanB (@100trillionUSD), treats
Bitcoin as a scarce commodity whose value correlates with the ratio of existing
supply (stock) to annual new production (flow).

    SF  = stock / flow
    ln(price) = alpha + beta * ln(SF)

Empirically calibrated constants (cross-asset model, 2020):
    alpha ≈ 14.6
    beta  ≈ 3.3

This module provides:
  - ``compute_sf_ratio``       → calculate the raw S2F ratio
  - ``stock_to_flow_price``    → the model-implied BTC price
  - ``s2f_model_price``        → wrapper that takes a data snapshot dict

References
----------
  - PlanB (2019) "Modeling Bitcoin Value with Scarcity":
    https://medium.com/@100trillionUSD/modeling-bitcoins-value-with-scarcity-91fa0fc03e25
"""
from __future__ import annotations

import math
import logging

logger = logging.getLogger(__name__)

# Price-calibrated constants derived from BTC spot data 2016-2024.
#
# Original PlanB (2019) used market-cap calibration: alpha=14.6, beta=3.3.
# Here we use a price-direct regression so the formula outputs USD/BTC:
#
#   Calibration anchors:
#     SF≈30 (epoch-3, ~2019)  → price ≈ $10,000
#     SF≈120 (epoch-4, 2024)  → price ≈ $80,000
#
#   Solving ln(P) = alpha + beta * ln(SF):
#     beta  = (ln(80k) - ln(10k)) / (ln(120) - ln(30)) ≈ 1.50
#     alpha = ln(10k) - beta * ln(30)                   ≈ 4.11
#
# These constants make the model output realistic USD price (not market cap).
_DEFAULT_ALPHA = 4.11
_DEFAULT_BETA  = 1.50

# Bitcoin hard-cap and epoch size
MAX_SUPPLY_BTC   = 21_000_000
EPOCH_BLOCKS     = 210_000
BLOCKS_PER_YEAR  = 52_560   # 144 blocks/day × 365


def compute_sf_ratio(
    total_mined_btc: float,
    block_reward_btc: float,
    blocks_per_day: float = 144.0,
) -> float:
    """
    Calculate the Stock-to-Flow ratio.

    Parameters
    ----------
    total_mined_btc   : BTC ever mined (stock)
    block_reward_btc  : Current block subsidy (flow driver)
    blocks_per_day    : Observed blocks per day (default 144)

    Returns
    -------
    float : SF ratio (stock / annual_flow)
    """
    if total_mined_btc <= 0:
        raise ValueError("total_mined_btc must be positive")

    annual_new_btc = block_reward_btc * blocks_per_day * 365.0

    if annual_new_btc <= 0:
        # Post all-halvings scenario — SF → ∞; cap at very high value
        logger.warning("Annual flow ≈ 0; capping SF at 10_000")
        return 10_000.0

    sf = total_mined_btc / annual_new_btc
    logger.debug("S2F: stock=%.0f  flow/yr=%.2f  SF=%.2f", total_mined_btc, annual_new_btc, sf)
    return sf


def stock_to_flow_price(
    sf_ratio: float,
    alpha: float = _DEFAULT_ALPHA,
    beta: float  = _DEFAULT_BETA,
) -> float:
    """
    Apply the S2F power-law to derive the model-implied price.

    price = exp(alpha + beta * ln(SF))

    Parameters
    ----------
    sf_ratio : Stock-to-Flow ratio
    alpha    : Intercept (default PlanB calibration)
    beta     : Slope / exponent (default PlanB calibration)

    Returns
    -------
    float : Model-implied USD price per BTC
    """
    if sf_ratio <= 0:
        return 0.0

    log_price = alpha + beta * math.log(sf_ratio)
    price = math.exp(log_price)
    logger.debug("S2F price: SF=%.2f  log_price=%.4f  price=%.2f", sf_ratio, log_price, price)
    return price


def s2f_model_price(snapshot: dict, cfg_s2f=None) -> dict[str, float]:
    """
    High-level entry point: extract fields from a data snapshot and return
    the S2F-implied price with diagnostics.

    Parameters
    ----------
    snapshot   : Combined data dict from ``fetcher.fetch_all()``
    cfg_s2f    : Optional S2FConfig; if None defaults are used

    Returns
    -------
    dict:
        model_price    : S2F implied USD price
        sf_ratio       : Raw SF ratio
        annual_flow    : Annual new BTC (flow)
        stock          : Total BTC mined (stock)
        model_name     : "stock_to_flow"
    """
    onchain = snapshot.get("onchain", {})

    total_mined_btc  = float(onchain.get("total_mined_btc",  19_852_000))
    block_reward_btc = float(onchain.get("block_reward_btc", 3.125))
    blocks_per_day   = float(onchain.get("blocks_per_day",   144.0))

    alpha = _DEFAULT_ALPHA
    beta  = _DEFAULT_BETA
    if cfg_s2f is not None:
        alpha = cfg_s2f.alpha
        beta  = cfg_s2f.beta

    sf = compute_sf_ratio(total_mined_btc, block_reward_btc, blocks_per_day)
    price = stock_to_flow_price(sf, alpha=alpha, beta=beta)

    annual_flow = block_reward_btc * blocks_per_day * 365.0

    return {
        "model_name":   "stock_to_flow",
        "model_price":  round(price, 2),
        "sf_ratio":     round(sf, 2),
        "annual_flow":  round(annual_flow, 2),
        "stock":        round(total_mined_btc, 0),
        "alpha":        alpha,
        "beta":         beta,
    }
