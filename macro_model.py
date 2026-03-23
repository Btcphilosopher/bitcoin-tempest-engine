"""
models/macro_model.py — Macro-monetary model for Bitcoin valuation.

Theory
------
Bitcoin competes with traditional store-of-value assets (gold, bonds) and
is increasingly used as a hedge against currency debasement.  This model
derives a BTC price target from four macro pillars:

1. **M2 Expansion**: As central banks expand money supply, the real purchasing
   power of fiat erodes.  Bitcoin's fixed supply means its USD price must rise
   proportionally to maintain the same purchasing power.

2. **Interest Rate Environment**: Real yields competing with Bitcoin as a
   store of value.  Higher real rates make BTC less attractive vs bonds.

3. **Inflation / CPI**: High inflation increases demand for hard assets and
   monetary alternatives like gold and Bitcoin.

4. **Gold Parity**: Bitcoin is often compared to gold.  We treat BTC as
   claiming an evolving fraction of gold's market cap based on adoption stage.

Model formula
-------------
    gold_mc        = gold_price × above_ground_gold_oz
    btc_gold_share = base_ratio + (inflation_boost × cpi_factor)
                                - (rate_sensitivity × real_rate)
                                + (m2_elasticity × m2_growth)
    fair_mc_from_gold = gold_mc × btc_gold_share
    gold_price_target = fair_mc_from_gold / total_mined_btc

    m2_adjustment   = (m2_current / m2_base) ^ m2_elasticity
    final_price     = gold_price_target × m2_adjustment

Constants
---------
    above_ground_gold_oz : ~6.5 billion troy oz (World Gold Council estimate)
    m2_base              : M2 reference level (we use long-run trend)
"""
from __future__ import annotations

import math
import logging
from typing import Any

logger = logging.getLogger(__name__)

# World Gold Council estimate of all above-ground gold (troy ounces)
ABOVE_GROUND_GOLD_OZ = 6_500_000_000

# M2 baseline for normalisation (US M2 in trillions, roughly pre-2020 level)
M2_BASELINE_TRILLIONS = 15.4

# Default macro parameters (from config defaults)
_DEFAULT_M2_ELASTICITY    =  0.70
_DEFAULT_RATE_SENSITIVITY = -0.30   # negative: higher rates → lower BTC
_DEFAULT_INFLATION_BOOST  =  0.40
_DEFAULT_BASE_GOLD_RATIO  =  0.10


def compute_gold_implied_price(
    gold_price_usd:   float,
    total_mined_btc:  float,
    base_gold_ratio:  float,
    cpi_yoy:          float,
    real_yield_10y:   float,
    m2_growth_yoy:    float,
    inflation_boost:  float,
    rate_sensitivity: float,
    m2_elasticity:    float,
) -> float:
    """
    Derive a BTC price target from gold's market cap and macro adjustments.

    Parameters
    ----------
    gold_price_usd    : Spot gold price (USD/oz)
    total_mined_btc   : BTC in circulation
    base_gold_ratio   : BTC's base share of gold market cap (e.g. 0.10 = 10%)
    cpi_yoy           : CPI YoY inflation (%)
    real_yield_10y    : 10Y real yield (%)
    m2_growth_yoy     : M2 YoY growth (%)
    inflation_boost   : Sensitivity to CPI for gold ratio expansion
    rate_sensitivity  : Sensitivity to real yield (negative = inverse)
    m2_elasticity     : Sensitivity to M2 growth

    Returns
    -------
    float : BTC price implied by gold parity + macro adjustments
    """
    gold_market_cap = gold_price_usd * ABOVE_GROUND_GOLD_OZ

    # CPI factor: normalise inflation around 2% Fed target
    cpi_factor = max(0.0, (cpi_yoy - 2.0) / 10.0)   # 0 at 2% CPI, 1 at 12%

    # Dynamic BTC-to-gold market cap ratio
    btc_gold_share = (
        base_gold_ratio
        + inflation_boost  * cpi_factor
        + rate_sensitivity * max(real_yield_10y, 0.0) / 10.0   # yield in [0,10]
        + m2_elasticity    * max(m2_growth_yoy, 0.0) / 100.0   # growth as fraction
    )
    btc_gold_share = max(0.01, min(1.0, btc_gold_share))  # clamp [1%, 100%]

    btc_market_cap = gold_market_cap * btc_gold_share
    price          = btc_market_cap / max(total_mined_btc, 1.0)

    logger.debug(
        "Gold model: gold_mc=$%.2fT  btc_share=%.4f  btc_mc=$%.2fT  price=$%.2f",
        gold_market_cap / 1e12, btc_gold_share, btc_market_cap / 1e12, price,
    )
    return price


def compute_m2_adjustment(
    m2_current_trillions: float,
    m2_elasticity:        float,
    m2_baseline:          float = M2_BASELINE_TRILLIONS,
) -> float:
    """
    Multiplicative M2-expansion adjustment factor.

    factor = (m2_current / m2_baseline)^elasticity

    Parameters
    ----------
    m2_current_trillions : Current US M2 (trillions USD)
    m2_elasticity        : Elasticity coefficient
    m2_baseline          : Reference M2 (pre-expansion)

    Returns
    -------
    float : Adjustment multiplier (>1 when M2 above baseline)
    """
    ratio  = m2_current_trillions / max(m2_baseline, 1.0)
    factor = ratio ** m2_elasticity
    logger.debug(
        "M2 adjustment: current=%.1fT  baseline=%.1fT  ratio=%.3f  factor=%.4f",
        m2_current_trillions, m2_baseline, ratio, factor,
    )
    return factor


def macro_model_price(snapshot: dict[str, Any], cfg_macro=None) -> dict[str, float]:
    """
    High-level entry point for the macro model.

    Combines the gold-parity price with an M2-expansion multiplier.

    Parameters
    ----------
    snapshot   : Combined data dict from ``fetcher.fetch_all()``
    cfg_macro  : Optional MacroConfig

    Returns
    -------
    dict:
        model_price       : Macro-implied BTC price (USD)
        gold_implied      : Gold parity price before M2 adjustment
        m2_adjustment     : M2 multiplier applied
        btc_gold_share    : Derived BTC/gold cap ratio
        model_name        : "macro"
    """
    m2_elasticity    = _DEFAULT_M2_ELASTICITY
    rate_sensitivity = _DEFAULT_RATE_SENSITIVITY
    inflation_boost  = _DEFAULT_INFLATION_BOOST
    base_gold_ratio  = _DEFAULT_BASE_GOLD_RATIO

    if cfg_macro is not None:
        m2_elasticity    = cfg_macro.m2_elasticity
        rate_sensitivity = cfg_macro.rate_sensitivity
        inflation_boost  = cfg_macro.inflation_boost
        base_gold_ratio  = cfg_macro.base_gold_ratio

    macro  = snapshot.get("macro",  {})
    onchain = snapshot.get("onchain", {})

    gold_price_usd      = float(macro.get("gold_price_usd",    2680.0))
    cpi_yoy             = float(macro.get("us_cpi_yoy_pct",    2.9))
    real_yield_10y      = float(macro.get("real_yield_10y_pct", 2.1))
    m2_trillions        = float(macro.get("m2_usd_trillions",   21.4))
    m2_growth_yoy       = float(macro.get("m2_growth_yoy_pct",  4.1))
    total_mined_btc     = float(onchain.get("total_mined_btc",  19_852_000))

    gold_price = compute_gold_implied_price(
        gold_price_usd   = gold_price_usd,
        total_mined_btc  = total_mined_btc,
        base_gold_ratio  = base_gold_ratio,
        cpi_yoy          = cpi_yoy,
        real_yield_10y   = real_yield_10y,
        m2_growth_yoy    = m2_growth_yoy,
        inflation_boost  = inflation_boost,
        rate_sensitivity = rate_sensitivity,
        m2_elasticity    = m2_elasticity,
    )

    m2_adj      = compute_m2_adjustment(m2_trillions, m2_elasticity)
    model_price = gold_price * m2_adj

    # Compute the realised share for output
    cpi_factor     = max(0.0, (cpi_yoy - 2.0) / 10.0)
    btc_gold_share = max(0.01, min(1.0,
        base_gold_ratio
        + inflation_boost  * cpi_factor
        + rate_sensitivity * max(real_yield_10y, 0.0) / 10.0
        + m2_elasticity    * max(m2_growth_yoy, 0.0) / 100.0
    ))

    return {
        "model_name":    "macro",
        "model_price":   round(model_price, 2),
        "gold_implied":  round(gold_price, 2),
        "m2_adjustment": round(m2_adj, 4),
        "btc_gold_share": round(btc_gold_share, 4),
        "gold_price_usd": gold_price_usd,
        "cpi_yoy":        cpi_yoy,
        "real_yield_10y": real_yield_10y,
        "m2_trillions":   m2_trillions,
    }
