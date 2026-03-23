"""
config.py — Centralised configuration loading for the Bitcoin IV Engine.

Reads config.yaml once at import time and exposes a typed AppConfig object.
Environment variables prefixed with BIVE_ override YAML values.

Usage:
    from config import cfg
    print(cfg.app.port)
"""
from __future__ import annotations

import os
import yaml
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Helper: merge env-variable overrides onto a nested dict
# ---------------------------------------------------------------------------

def _apply_env_overrides(data: dict[str, Any]) -> None:
    """Walk BIVE_* env vars and override matching YAML keys (double-underscore = nesting)."""
    prefix = "BIVE_"
    for key, val in os.environ.items():
        if not key.startswith(prefix):
            continue
        parts = key[len(prefix):].lower().split("__")
        node = data
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = val


# ---------------------------------------------------------------------------
# Typed sub-config dataclasses
# ---------------------------------------------------------------------------

@dataclass
class AppConfig:
    name: str = "Bitcoin Intrinsic Value Engine"
    version: str = "1.0.0"
    host: str = "0.0.0.0"
    port: int = 8000
    debug: bool = False
    log_level: str = "INFO"


@dataclass
class DataSourceConfig:
    coingecko_base_url: str = "https://api.coingecko.com/api/v3"
    blockchain_info_stats_url: str = "https://api.blockchain.info/stats"
    mempool_base_url: str = "https://mempool.space/api"
    fred_base_url: str = "https://api.stlouisfed.org/fred/series/observations"
    fred_api_key: str = ""
    lightning_base_url: str = "https://1ml.com/statistics"
    timeout: int = 15
    use_sample_data_on_failure: bool = True


@dataclass
class CacheConfig:
    ttl_seconds: int = 300
    market_price_ttl: int = 60
    macro_ttl: int = 3600
    backend: str = "memory"
    redis_url: str = "redis://localhost:6379/0"


@dataclass
class S2FConfig:
    alpha: float = 14.6
    beta: float = 3.3


@dataclass
class ProductionConfig:
    asic_efficiency_j_per_th: float = 30.0
    electricity_usd_per_kwh: float = 0.05
    overhead_multiplier: float = 1.20
    miner_profit_margin: float = 0.10


@dataclass
class MetcalfeConfig:
    exponent: float = 1.75
    calibration_k: float = 1.5e-5


@dataclass
class MacroConfig:
    m2_elasticity: float = 0.7
    rate_sensitivity: float = -0.3
    inflation_boost: float = 0.4
    base_gold_ratio: float = 0.1


@dataclass
class ConfidenceConfig:
    high_agreement_threshold: float = 0.15
    medium_agreement_threshold: float = 0.30


@dataclass
class ModelWeights:
    stock_to_flow: float = 0.25
    production_cost: float = 0.30
    metcalfe: float = 0.25
    macro: float = 0.20


@dataclass
class ModelConfig:
    weights: ModelWeights = field(default_factory=ModelWeights)
    s2f: S2FConfig = field(default_factory=S2FConfig)
    production: ProductionConfig = field(default_factory=ProductionConfig)
    metcalfe: MetcalfeConfig = field(default_factory=MetcalfeConfig)
    macro: MacroConfig = field(default_factory=MacroConfig)
    confidence: ConfidenceConfig = field(default_factory=ConfidenceConfig)


@dataclass
class BacktestConfig:
    start_date: str = "2020-01-01"
    end_date: str = "2024-12-31"
    interval: str = "monthly"
    sample_data_file: str = "data/sample_data.json"


@dataclass
class AlertConfig:
    undervaluation_threshold: float = -0.20
    overvaluation_threshold: float = 0.30
    enabled: bool = True


@dataclass
class Config:
    app: AppConfig = field(default_factory=AppConfig)
    data_sources: DataSourceConfig = field(default_factory=DataSourceConfig)
    cache: CacheConfig = field(default_factory=CacheConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    backtest: BacktestConfig = field(default_factory=BacktestConfig)
    alerts: AlertConfig = field(default_factory=AlertConfig)


# ---------------------------------------------------------------------------
# Loader
# ---------------------------------------------------------------------------

def _load_config(path: str | Path = "config.yaml") -> Config:
    """Parse YAML, apply env overrides, and hydrate into Config dataclasses."""
    yaml_path = Path(path)

    # Walk up parent directories to find config.yaml (supports running from backend/)
    for parent in [yaml_path.parent, Path(__file__).parent, Path(__file__).parent.parent]:
        candidate = parent / yaml_path.name
        if candidate.exists():
            yaml_path = candidate
            break

    raw: dict[str, Any] = {}
    if yaml_path.exists():
        with open(yaml_path, "r") as fh:
            raw = yaml.safe_load(fh) or {}
    _apply_env_overrides(raw)

    ds_raw = raw.get("data_sources", {})
    model_raw = raw.get("model", {})
    weights_raw = model_raw.get("weights", {})

    return Config(
        app=AppConfig(**{k: v for k, v in raw.get("app", {}).items() if hasattr(AppConfig, k)}),
        data_sources=DataSourceConfig(
            coingecko_base_url=ds_raw.get("coingecko", {}).get("base_url", "https://api.coingecko.com/api/v3"),
            blockchain_info_stats_url=ds_raw.get("blockchain_info", {}).get("stats_url", "https://api.blockchain.info/stats"),
            mempool_base_url=ds_raw.get("mempool", {}).get("base_url", "https://mempool.space/api"),
            fred_base_url=ds_raw.get("fred", {}).get("base_url", "https://api.stlouisfed.org/fred/series/observations"),
            fred_api_key=ds_raw.get("fred", {}).get("api_key", ""),
            lightning_base_url=ds_raw.get("lightning", {}).get("base_url", "https://1ml.com/statistics"),
            timeout=ds_raw.get("coingecko", {}).get("timeout", 15),
            use_sample_data_on_failure=ds_raw.get("use_sample_data_on_failure", True),
        ),
        cache=CacheConfig(**{k: v for k, v in raw.get("cache", {}).items() if hasattr(CacheConfig, k)}),
        model=ModelConfig(
            weights=ModelWeights(**{k: v for k, v in weights_raw.items() if hasattr(ModelWeights, k)}),
            s2f=S2FConfig(**{k: v for k, v in model_raw.get("s2f", {}).items()}),
            production=ProductionConfig(**{k: v for k, v in model_raw.get("production", {}).items()}),
            metcalfe=MetcalfeConfig(**{k: v for k, v in model_raw.get("metcalfe", {}).items()}),
            macro=MacroConfig(**{k: v for k, v in model_raw.get("macro", {}).items()}),
            confidence=ConfidenceConfig(**{k: v for k, v in model_raw.get("confidence", {}).items()}),
        ),
        backtest=BacktestConfig(**{k: v for k, v in raw.get("backtest", {}).items() if hasattr(BacktestConfig, k)}),
        alerts=AlertConfig(**{k: v for k, v in raw.get("alerts", {}).items() if hasattr(AlertConfig, k)}),
    )


# Module-level singleton — imported everywhere as `from config import cfg`
cfg: Config = _load_config()
