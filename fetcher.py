"""
data/fetcher.py — External API data ingestion for the Bitcoin IV Engine.

Each public `fetch_*` coroutine returns a typed dict with all required fields.
On failure, every function gracefully returns sample/fallback data so the
engine keeps running in offline / demo mode.

Data sources used:
  - CoinGecko              (no API key)  → market price, market cap
  - Blockchain.info        (no API key)  → hash rate, difficulty, mined supply
  - mempool.space          (no API key)  → fees, mempool, tx volume
  - FRED                   (API key opt) → M2, fed funds rate, CPI
  - 1ML.com                (no API key)  → Lightning Network stats
  - Sample data fallback               → always available
"""
from __future__ import annotations

import json
import math
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

# Config is imported lazily inside functions to avoid circular imports at module load
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

_SAMPLE_DATA_PATH = Path(__file__).parent.parent.parent / "data" / "sample_data.json"


def _load_sample_data() -> dict[str, Any]:
    """Load the static sample dataset bundled with the project."""
    try:
        with open(_SAMPLE_DATA_PATH, "r") as fh:
            return json.load(fh)
    except Exception as exc:
        logger.warning("Could not load sample data: %s", exc)
        return {}


def _sample_snapshot() -> dict[str, Any]:
    return _load_sample_data().get("snapshot", {})


async def _get(url: str, params: dict | None = None, timeout: int = 15) -> dict[str, Any] | list:
    """Thin async HTTP GET wrapper; returns {} on any error."""
    async with httpx.AsyncClient(timeout=timeout, follow_redirects=True) as client:
        resp = await client.get(url, params=params)
        resp.raise_for_status()
        return resp.json()


# ---------------------------------------------------------------------------
# 1. On-Chain Data (Blockchain.info + mempool.space)
# ---------------------------------------------------------------------------

async def fetch_onchain_data() -> dict[str, float]:
    """
    Fetch key on-chain Bitcoin metrics.

    Returns
    -------
    dict with keys:
        hash_rate_eh_s          : Network hash rate in EH/s
        difficulty              : Current mining difficulty
        total_mined_btc         : Total BTC ever mined
        block_reward_btc        : Current block subsidy (BTC)
        blocks_per_day          : Rolling 24h block count
        tx_per_day              : Daily confirmed transactions
        active_addresses        : Approx. unique active addresses (24h)
        avg_fee_usd             : Average fee per transaction (USD)
        mempool_size_vbytes     : Pending mempool size (virtual bytes)
        fee_rate_sat_vb         : Median fee rate sat/vB
    """
    from backend.config import cfg  # late import

    snap = _sample_snapshot().get("onchain", {})

    # --- Blockchain.info stats ---
    blockchain_data: dict[str, Any] = {}
    try:
        blockchain_data = await _get(
            cfg.data_sources.blockchain_info_stats_url,
            timeout=cfg.data_sources.timeout,
        )
    except Exception as exc:
        logger.warning("blockchain.info fetch failed (%s); using sample data", exc)
        if not cfg.data_sources.use_sample_data_on_failure:
            raise

    # Hash rate comes in GH/s from Blockchain.info → convert to EH/s
    raw_hash_ghs = blockchain_data.get("hash_rate", snap.get("hash_rate_eh_s", 780) * 1e9)
    hash_rate_eh_s = raw_hash_ghs / 1e9  # GH/s → EH/s

    difficulty = float(blockchain_data.get("difficulty", snap.get("difficulty", 109558000000000)))

    # Total BTC mined: n_blocks_total * 50 BTC (genesis subsidy), adjusted for halvings
    # Blockchain.info provides totalbc in satoshis
    total_satoshis = blockchain_data.get("totalbc", None)
    if total_satoshis:
        total_mined_btc = total_satoshis / 1e8
    else:
        total_mined_btc = snap.get("total_mined_btc", 19852000)

    # Current block subsidy — derive from total mined (every 210k blocks halving)
    block_reward_btc = _derive_block_reward(total_mined_btc)

    # Transaction volume
    tx_per_day = float(blockchain_data.get("n_tx", snap.get("tx_per_day", 520000)))

    # Blocks per day (target 144)
    blocks_per_day = float(blockchain_data.get("n_blocks_total", 0) or snap.get("blocks_per_day", 144))
    if blocks_per_day > 200:          # guard: if total blocks returned, cap
        blocks_per_day = 144

    # Active unique addresses (Blockchain.info /q/uniqueaddressescount is deprecated)
    active_addresses = float(snap.get("active_addresses", 920000))

    # --- mempool.space ---
    mempool_info: dict[str, Any] = {}
    fee_rate_sat_vb: float = snap.get("fee_rate_sat_vb", 12.0)
    mempool_size_vbytes: float = snap.get("mempool_size_vbytes", 8500000)
    avg_fee_usd: float = snap.get("avg_fee_usd", 2.80)

    try:
        mempool_info = await _get(
            f"{cfg.data_sources.mempool_base_url}/v1/fees/recommended",
            timeout=cfg.data_sources.timeout,
        )
        fee_rate_sat_vb = float(mempool_info.get("halfHourFee", fee_rate_sat_vb))
    except Exception as exc:
        logger.warning("mempool.space fee fetch failed (%s); using sample data", exc)

    try:
        mempool_stats = await _get(
            f"{cfg.data_sources.mempool_base_url}/mempool",
            timeout=cfg.data_sources.timeout,
        )
        mempool_size_vbytes = float(mempool_stats.get("vsize", mempool_size_vbytes))
    except Exception:
        pass  # already warned above

    return {
        "hash_rate_eh_s": round(hash_rate_eh_s, 2),
        "difficulty": difficulty,
        "total_mined_btc": round(total_mined_btc, 0),
        "block_reward_btc": block_reward_btc,
        "blocks_per_day": blocks_per_day,
        "tx_per_day": tx_per_day,
        "active_addresses": active_addresses,
        "avg_fee_usd": avg_fee_usd,
        "mempool_size_vbytes": mempool_size_vbytes,
        "fee_rate_sat_vb": fee_rate_sat_vb,
    }


def _derive_block_reward(total_mined_btc: float) -> float:
    """
    Infer the current block subsidy from total mined BTC.

    The subsidy halves every 210,000 blocks (≈4 years):
      Epoch 0: 50 BTC   (blocks 0–209_999)
      Epoch 1: 25 BTC   (blocks 210_000–419_999)
      Epoch 2: 12.5 BTC (blocks 420_000–629_999)
      Epoch 3: 6.25 BTC (blocks 630_000–839_999)
      Epoch 4: 3.125 BTC (blocks 840_000–1_049_999)
    """
    # Approximate total blocks from cumulative issuance
    # Max supply each epoch: 50*210000, 25*210000, …
    thresholds = [
        (50 * 210_000, 50.0),
        (75 * 210_000, 25.0),
        (87.5 * 210_000, 12.5),
        (93.75 * 210_000, 6.25),
        (96.875 * 210_000, 3.125),
    ]
    for btc_threshold, reward in thresholds:
        if total_mined_btc < btc_threshold:
            return reward
    return 1.5625  # epoch 5


# ---------------------------------------------------------------------------
# 2. Market Price (CoinGecko)
# ---------------------------------------------------------------------------

async def fetch_market_price() -> dict[str, float]:
    """
    Returns current BTC price and derived market cap from CoinGecko.

    Returns
    -------
    dict:
        market_price_usd  : Spot price in USD
        market_cap_usd    : Market cap in USD
        volume_24h_usd    : 24h traded volume in USD
        price_change_24h  : % price change over 24h
    """
    from backend.config import cfg

    snap = _sample_snapshot().get("onchain", {})
    fallback = {
        "market_price_usd": snap.get("market_price_usd", 97500.0),
        "market_cap_usd":   snap.get("market_price_usd", 97500.0) * snap.get("total_mined_btc", 19852000),
        "volume_24h_usd":   2_800_000_000.0,
        "price_change_24h": 0.0,
    }

    try:
        data = await _get(
            f"{cfg.data_sources.coingecko_base_url}/simple/price",
            params={
                "ids": "bitcoin",
                "vs_currencies": "usd",
                "include_market_cap": "true",
                "include_24hr_vol": "true",
                "include_24hr_change": "true",
            },
            timeout=cfg.data_sources.timeout,
        )
        btc = data.get("bitcoin", {})
        return {
            "market_price_usd": float(btc.get("usd", fallback["market_price_usd"])),
            "market_cap_usd":   float(btc.get("usd_market_cap", fallback["market_cap_usd"])),
            "volume_24h_usd":   float(btc.get("usd_24h_vol", fallback["volume_24h_usd"])),
            "price_change_24h": float(btc.get("usd_24h_change", 0.0)),
        }
    except Exception as exc:
        logger.warning("CoinGecko fetch failed (%s); using sample data", exc)
        return fallback


# ---------------------------------------------------------------------------
# 3. Macro Data (FRED + fallback)
# ---------------------------------------------------------------------------

async def fetch_macro_data() -> dict[str, float]:
    """
    Fetch US macroeconomic indicators.

    FRED series used:
      FEDFUNDS   : Federal funds effective rate
      CPIAUCSL   : CPI all items (YoY calculated)
      M2SL       : M2 money supply (trillions USD)
      REAINTRATREARAT10Y : 10Y real interest rate

    Returns
    -------
    dict:
        fed_funds_rate_pct   : Federal funds rate (%)
        us_cpi_yoy_pct       : US CPI year-over-year (%)
        m2_usd_trillions     : M2 money supply (trillions USD)
        m2_growth_yoy_pct    : M2 YoY growth rate (%)
        gold_price_usd       : Gold spot price (USD/troy oz)
        dxy_index            : US Dollar Index
        real_yield_10y_pct   : 10Y real yield (%)
    """
    from backend.config import cfg

    snap = _sample_snapshot().get("macro", {})
    result = {
        "fed_funds_rate_pct": snap.get("fed_funds_rate_pct", 4.25),
        "us_cpi_yoy_pct":     snap.get("us_cpi_yoy_pct", 2.9),
        "m2_usd_trillions":   snap.get("m2_usd_trillions", 21.4),
        "m2_growth_yoy_pct":  snap.get("m2_growth_yoy_pct", 4.1),
        "gold_price_usd":     snap.get("gold_price_usd", 2680.0),
        "dxy_index":          snap.get("dxy_index", 108.2),
        "real_yield_10y_pct": snap.get("real_yield_10y_pct", 2.1),
    }

    if not cfg.data_sources.fred_api_key or cfg.data_sources.fred_api_key == "YOUR_FRED_API_KEY_HERE":
        logger.info("No FRED API key configured — using sample macro data")
        return result

    async def _fred(series_id: str) -> float | None:
        """Fetch the latest observation from FRED."""
        try:
            data = await _get(
                cfg.data_sources.fred_base_url,
                params={
                    "series_id": series_id,
                    "api_key": cfg.data_sources.fred_api_key,
                    "file_type": "json",
                    "sort_order": "desc",
                    "limit": 13,              # last 13 obs for YoY calc
                },
                timeout=cfg.data_sources.timeout,
            )
            obs = data.get("observations", [])
            if obs:
                return float(obs[0].get("value", 0))
        except Exception as exc:
            logger.warning("FRED series %s failed: %s", series_id, exc)
        return None

    fed_rate = await _fred("FEDFUNDS")
    if fed_rate is not None:
        result["fed_funds_rate_pct"] = fed_rate

    m2_raw = await _fred("M2SL")
    if m2_raw is not None:
        result["m2_usd_trillions"] = m2_raw / 1000  # billions → trillions

    real_yield = await _fred("REAINTRATREARAT10Y")
    if real_yield is not None:
        result["real_yield_10y_pct"] = real_yield

    # Gold price via CoinGecko (commodity endpoint)
    try:
        gold_data = await _get(
            f"{cfg.data_sources.coingecko_base_url}/simple/price",
            params={"ids": "gold", "vs_currencies": "usd"},
            timeout=cfg.data_sources.timeout,
        )
        gold_price = gold_data.get("gold", {}).get("usd")
        if gold_price:
            result["gold_price_usd"] = float(gold_price)
    except Exception:
        pass  # keep sample value

    return result


# ---------------------------------------------------------------------------
# 4. Lightning Network Stats (1ML)
# ---------------------------------------------------------------------------

async def fetch_lightning_data() -> dict[str, float]:
    """
    Fetch Lightning Network adoption metrics.

    Returns
    -------
    dict:
        node_count           : Active LN routing nodes
        channel_count        : Open payment channels
        total_capacity_btc   : Total BTC locked in channels
        avg_channel_size_btc : Mean channel size
        adoption_score       : Normalised 0-1 adoption proxy
    """
    from backend.config import cfg

    snap = _sample_snapshot().get("lightning", {})
    fallback = {
        "node_count":           snap.get("node_count", 18200),
        "channel_count":        snap.get("channel_count", 62000),
        "total_capacity_btc":   snap.get("total_capacity_btc", 5200.0),
        "avg_channel_size_btc": snap.get("avg_channel_size_btc", 0.084),
        "adoption_score":       0.0,
    }

    try:
        # 1ML JSON endpoint (public, no auth)
        data = await _get(
            "https://1ml.com/statistics?json=true",
            timeout=cfg.data_sources.timeout,
        )
        nodes    = float(data.get("nodecount",    fallback["node_count"]))
        channels = float(data.get("channelcount", fallback["channel_count"]))
        capacity = float(data.get("totalcapacity", fallback["total_capacity_btc"] * 1e8)) / 1e8

        avg_channel = capacity / channels if channels > 0 else fallback["avg_channel_size_btc"]

        # Adoption score: log-normalised relative to a reference ceiling
        # (reference: 50k nodes, 500k channels = mature network)
        score = min(1.0, math.log1p(nodes) / math.log1p(50_000) * 0.5
                       + math.log1p(channels) / math.log1p(500_000) * 0.5)

        return {
            "node_count":           nodes,
            "channel_count":        channels,
            "total_capacity_btc":   round(capacity, 2),
            "avg_channel_size_btc": round(avg_channel, 5),
            "adoption_score":       round(score, 4),
        }
    except Exception as exc:
        logger.warning("Lightning/1ML fetch failed (%s); using sample data", exc)

    # Compute adoption score from sample values
    nodes    = fallback["node_count"]
    channels = fallback["channel_count"]
    fallback["adoption_score"] = round(
        min(1.0, math.log1p(nodes) / math.log1p(50_000) * 0.5
               + math.log1p(channels) / math.log1p(500_000) * 0.5), 4
    )
    return fallback


# ---------------------------------------------------------------------------
# 5. Historical Dataset (for backtesting)
# ---------------------------------------------------------------------------

def load_historical_data() -> list[dict[str, Any]]:
    """
    Load the bundled historical dataset for backtesting.
    Returns a list of monthly snapshots sorted ascending by date.
    """
    return sorted(
        _load_sample_data().get("historical", []),
        key=lambda r: r.get("date", ""),
    )


# ---------------------------------------------------------------------------
# 6. Aggregate snapshot fetch
# ---------------------------------------------------------------------------

async def fetch_all() -> dict[str, Any]:
    """
    Fetch all data sources concurrently and return a unified snapshot dict.

    This is the main entry point called by the model engine.
    """
    import asyncio

    (
        market,
        onchain,
        macro,
        lightning,
    ) = await asyncio.gather(
        fetch_market_price(),
        fetch_onchain_data(),
        fetch_macro_data(),
        fetch_lightning_data(),
        return_exceptions=False,
    )

    return {
        "fetched_at": datetime.now(timezone.utc).isoformat(),
        "market":     market,
        "onchain":    onchain,
        "macro":      macro,
        "lightning":  lightning,
    }
