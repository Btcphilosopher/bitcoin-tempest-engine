"""
models/production_cost.py — Mining production cost model for Bitcoin valuation.

Theory
------
The production cost model treats Bitcoin like a commodity whose price cannot
sustainably fall below the marginal cost of production for an extended period
— miners will either capitulate or the network difficulty will adjust downward
until equilibrium is restored.

    cost_per_btc = (daily_energy_kwh × electricity_$/kWh × overhead) / daily_btc
    thermodynamic_value = cost_per_btc × (1 + profit_margin)

Energy estimation
-----------------
We estimate the total network power consumption from:
  1. Network hash rate (EH/s)
  2. Average ASIC efficiency (Joules per TH/s) — weighted average of
     currently deployed hardware generation
  3. Power Conversion:
       power_GW = hash_rate_EH_s × 1e6 (TH/s per EH/s) × efficiency_J_per_TH / 1e9
  4. Daily energy: power_GW × 24 h = GWh/day = 1000 MWh/day

Empirically, the Cambridge Centre for Alternative Finance (CCAF) Bitcoin
Electricity Consumption Index (CBECI) shows the network's power consumption
tracks closely with hash rate × average ASIC efficiency.

References
----------
  - CBECI: https://ccaf.io/cbeci/index
  - Charles Edwards "Bitcoin's Energy Value" (2019):
    https://medium.com/capriole/bitcoin-value-a-value-investor-s-guide-to-bitcoin-f02702ef17c9
"""
from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)

# Physical constants
J_PER_KWH = 3_600_000.0     # Joules in one kWh
TH_PER_EH  = 1_000_000.0    # TH/s in 1 EH/s


def estimate_network_power_gw(
    hash_rate_eh_s: float,
    asic_efficiency_j_per_th: float,
) -> float:
    """
    Estimate total Bitcoin network power consumption in Gigawatts.

    Parameters
    ----------
    hash_rate_eh_s          : Network hash rate (EH/s)
    asic_efficiency_j_per_th: Average energy per terahash (J/TH)

    Returns
    -------
    float : Network power in GW
    """
    hash_th_s   = hash_rate_eh_s * TH_PER_EH          # EH/s → TH/s
    power_watts = hash_th_s * asic_efficiency_j_per_th # TH/s × J/TH = Watts
    power_gw    = power_watts / 1e9
    logger.debug(
        "Network power: %.2f EH/s × %.1f J/TH = %.2f GW",
        hash_rate_eh_s, asic_efficiency_j_per_th, power_gw,
    )
    return power_gw


def estimate_daily_energy_kwh(power_gw: float) -> float:
    """Convert constant power (GW) → daily energy consumption (kWh)."""
    return power_gw * 1_000_000 * 24.0   # GW → MW × 24 h = MWh → × 1000 = kWh
    # 1 GW × 24 h = 24 GWh = 24_000 MWh = 24_000_000 kWh


def compute_cost_per_btc(
    daily_energy_kwh: float,
    electricity_usd_per_kwh: float,
    daily_btc_mined: float,
    overhead_multiplier: float,
) -> float:
    """
    Compute the energy-based cost to mine one BTC.

    Parameters
    ----------
    daily_energy_kwh        : Total network energy per day (kWh)
    electricity_usd_per_kwh : Blended electricity price ($/kWh)
    daily_btc_mined         : BTC produced per day (block_reward × blocks)
    overhead_multiplier     : Factor for non-electricity costs (cooling, hardware, etc.)

    Returns
    -------
    float : Cost per BTC in USD
    """
    if daily_btc_mined <= 0:
        logger.warning("daily_btc_mined is zero; production cost undefined")
        return 0.0

    raw_energy_cost = daily_energy_kwh * electricity_usd_per_kwh
    total_cost      = raw_energy_cost * overhead_multiplier
    cost_per_btc    = total_cost / daily_btc_mined

    logger.debug(
        "Production cost: %.0f kWh/day × $%.4f × %.2f overhead / %.4f BTC = $%.2f",
        daily_energy_kwh, electricity_usd_per_kwh, overhead_multiplier,
        daily_btc_mined, cost_per_btc,
    )
    return cost_per_btc


def production_cost_model_price(snapshot: dict[str, Any], cfg_prod=None) -> dict[str, float]:
    """
    High-level entry point: compute the mining production-cost implied price.

    Parameters
    ----------
    snapshot : Combined data dict from ``fetcher.fetch_all()``
    cfg_prod : Optional ProductionConfig; if None, defaults are used

    Returns
    -------
    dict:
        model_price          : Production-cost implied price (USD)
        cost_per_btc         : Bare mining cost per BTC
        network_power_gw     : Estimated network power draw (GW)
        daily_energy_twh     : Daily energy (TWh)
        daily_btc_mined      : BTC produced per day
        model_name           : "production_cost"
    """
    # Defaults (can be overridden via cfg_prod)
    asic_eff_j_per_th   = 30.0
    elec_usd_per_kwh    = 0.05
    overhead_mult       = 1.20
    profit_margin       = 0.10

    if cfg_prod is not None:
        asic_eff_j_per_th = cfg_prod.asic_efficiency_j_per_th
        elec_usd_per_kwh  = cfg_prod.electricity_usd_per_kwh
        overhead_mult     = cfg_prod.overhead_multiplier
        profit_margin     = cfg_prod.miner_profit_margin

    onchain = snapshot.get("onchain", {})
    hash_rate_eh_s   = float(onchain.get("hash_rate_eh_s",   780.0))
    block_reward_btc = float(onchain.get("block_reward_btc", 3.125))
    blocks_per_day   = float(onchain.get("blocks_per_day",   144.0))

    # Fee revenue also matters: total daily BTC income = subsidy + fees
    avg_fee_usd      = float(onchain.get("avg_fee_usd",      2.80))
    tx_per_day       = float(onchain.get("tx_per_day",       520_000))
    market_price     = float(snapshot.get("market", {}).get("market_price_usd", 97500.0))

    # BTC subsidy per day
    daily_subsidy_btc = block_reward_btc * blocks_per_day

    # Fee revenue in BTC
    fee_revenue_usd = avg_fee_usd * tx_per_day
    fee_revenue_btc = fee_revenue_usd / max(market_price, 1.0)
    daily_btc_mined = daily_subsidy_btc + fee_revenue_btc

    # Energy model
    power_gw         = estimate_network_power_gw(hash_rate_eh_s, asic_eff_j_per_th)
    daily_energy_kwh = estimate_daily_energy_kwh(power_gw)
    daily_energy_twh = daily_energy_kwh / 1e9

    cost_per_btc = compute_cost_per_btc(
        daily_energy_kwh,
        elec_usd_per_kwh,
        daily_btc_mined,
        overhead_mult,
    )

    # Add profit margin to get the "fair price" miners need to sustain operations
    model_price = cost_per_btc * (1.0 + profit_margin)

    return {
        "model_name":       "production_cost",
        "model_price":      round(model_price, 2),
        "cost_per_btc":     round(cost_per_btc, 2),
        "network_power_gw": round(power_gw, 2),
        "daily_energy_twh": round(daily_energy_twh, 4),
        "daily_btc_mined":  round(daily_btc_mined, 4),
        "asic_eff_j_per_th": asic_eff_j_per_th,
        "elec_usd_per_kwh":  elec_usd_per_kwh,
    }
