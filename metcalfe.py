"""
models/metcalfe.py — Metcalfe's Law network valuation model for Bitcoin.

Theory
------
Metcalfe's Law states that the value of a network is proportional to the
square of its number of connected users:

    V ∝ n²

Applied to Bitcoin, we use active addresses or transaction count as a proxy
for network participants (n).  Empirical research suggests a slightly
sub-quadratic relationship (exponent ~1.69–1.75) fits Bitcoin better than the
pure quadratic form.

    market_cap = k × n^exponent
    price = market_cap / total_supply

Calibration
-----------
We calibrate k against the long-run historical series.  For a simpler
parameterisation (suitable for real-time use without regression), we use the
known approximate values:

    k ≈ 1.5e-5   (empirically derived from Bitcoin data 2012-2024)
    exponent ≈ 1.75

The calibration constant k absorbs unit scaling such that n in raw address
count (e.g. 900_000) and total_supply in BTC yields a USD price.

References
----------
  - Metcalfe, B. (2013). "Metcalfe's Law after 40 Years of Ethernet"
  - Peterson, T. (2018). "Metcalfe's Law as a Model for Bitcoin's Value":
    https://papers.ssrn.com/sol3/papers.cfm?abstract_id=3078248
  - Wheatley, S. et al. (2019). "Are Bitcoin Bubbles Predictable?"
"""
from __future__ import annotations

import math
import logging
from typing import Any

logger = logging.getLogger(__name__)

# Calibration: at 920k active addresses and 19.85M BTC supply → price ≈ $97k
# market_cap = k × n^1.75
# 1.9e12 = k × (920_000)^1.75  →  k ≈ 65.0
_DEFAULT_EXPONENT = 1.75
_DEFAULT_K        = 65.0   # market cap in USD = k × (active_addresses)^exponent

# Transaction-weighted variant constants (secondary signal)
_TX_EXPONENT = 1.5
_TX_K        = 0.02          # price = k × tx_per_day^exp / supply

BTC_MAX_SUPPLY = 21_000_000


def metcalfe_market_cap(
    active_addresses: float,
    exponent: float = _DEFAULT_EXPONENT,
    k: float        = _DEFAULT_K,
) -> float:
    """
    Estimate Bitcoin's market cap using address-count Metcalfe model.

    Parameters
    ----------
    active_addresses : Unique active addresses in past 24 h
    exponent         : Network effect exponent (default 1.75)
    k                : Calibration constant

    Returns
    -------
    float : Estimated market cap (USD)
    """
    if active_addresses <= 0:
        return 0.0

    market_cap = k * (active_addresses ** exponent)
    logger.debug(
        "Metcalfe: n=%.0f  exp=%.2f  k=%.2e  market_cap=$%.2f B",
        active_addresses, exponent, k, market_cap / 1e9,
    )
    return market_cap


def metcalfe_price(
    market_cap: float,
    total_mined_btc: float,
) -> float:
    """
    Convert estimated market cap to a per-BTC price.

    Parameters
    ----------
    market_cap      : Estimated market cap (USD)
    total_mined_btc : BTC in circulation

    Returns
    -------
    float : USD price per BTC
    """
    if total_mined_btc <= 0:
        return 0.0
    return market_cap / total_mined_btc


def tx_weighted_price(
    tx_per_day: float,
    total_mined_btc: float,
    k:        float = _TX_K,
    exponent: float = _TX_EXPONENT,
) -> float:
    """
    Alternative Metcalfe signal using transaction volume as the network metric.

    price = k × tx_per_day^exponent / total_mined_btc

    Parameters
    ----------
    tx_per_day      : Daily confirmed transaction count
    total_mined_btc : BTC in circulation
    k               : Calibration constant
    exponent        : Network effect exponent

    Returns
    -------
    float : USD price per BTC
    """
    if tx_per_day <= 0 or total_mined_btc <= 0:
        return 0.0
    return k * (tx_per_day ** exponent) / total_mined_btc


def metcalfe_model_price(snapshot: dict[str, Any], cfg_metcalfe=None) -> dict[str, float]:
    """
    High-level entry point for Metcalfe model.

    Blends two signals:
      - Address-count Metcalfe (weight 0.6)
      - Transaction-count Metcalfe (weight 0.4)

    Parameters
    ----------
    snapshot       : Combined data dict from ``fetcher.fetch_all()``
    cfg_metcalfe   : Optional MetcalfeConfig

    Returns
    -------
    dict:
        model_price        : Blended Metcalfe-implied price (USD)
        address_price      : Address-based estimate
        tx_price           : Transaction-based estimate
        active_addresses   : Input n (addresses)
        tx_per_day         : Input n (transactions)
        model_name         : "metcalfe"
    """
    exponent = _DEFAULT_EXPONENT
    k        = _DEFAULT_K

    if cfg_metcalfe is not None:
        exponent = cfg_metcalfe.exponent
        k        = cfg_metcalfe.calibration_k

    onchain = snapshot.get("onchain", {})
    active_addresses = float(onchain.get("active_addresses", 920_000))
    tx_per_day       = float(onchain.get("tx_per_day",       520_000))
    total_mined_btc  = float(onchain.get("total_mined_btc",  19_852_000))

    # --- Signal 1: Address Metcalfe ---
    mc  = metcalfe_market_cap(active_addresses, exponent=exponent, k=k)
    p1  = metcalfe_price(mc, total_mined_btc)

    # --- Signal 2: Transaction Metcalfe ---
    p2  = tx_weighted_price(tx_per_day, total_mined_btc)

    # Blend: 60% address, 40% tx
    WEIGHT_ADDR = 0.60
    WEIGHT_TX   = 0.40
    model_price = WEIGHT_ADDR * p1 + WEIGHT_TX * p2

    # --- Lightning network adoption boost ---
    lightning   = snapshot.get("lightning", {})
    adoption_score = float(lightning.get("adoption_score", 0.0))
    # Small multiplicative bonus (up to +15% at full adoption)
    ln_multiplier  = 1.0 + 0.15 * adoption_score
    model_price   *= ln_multiplier

    logger.debug(
        "Metcalfe: addr_price=$%.2f  tx_price=$%.2f  ln_mult=%.4f  final=$%.2f",
        p1, p2, ln_multiplier, model_price,
    )

    return {
        "model_name":       "metcalfe",
        "model_price":      round(model_price, 2),
        "address_price":    round(p1, 2),
        "tx_price":         round(p2, 2),
        "active_addresses": active_addresses,
        "tx_per_day":       tx_per_day,
        "ln_multiplier":    round(ln_multiplier, 4),
        "exponent":         exponent,
        "k":                k,
    }
