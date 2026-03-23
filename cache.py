"""
data/cache.py — Lightweight async-safe in-memory cache with per-key TTL.

Wraps any async coroutine so callers can write:

    value = await cache.get_or_fetch("onchain", fetch_onchain_data)

On a cache hit the coroutine is never called.  On a miss it is awaited,
the result stored, and then returned.

A global ``app_cache`` singleton is instantiated at the bottom of this module
and imported everywhere as:

    from backend.data.cache import app_cache
"""
from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, TypeVar

logger = logging.getLogger(__name__)

T = TypeVar("T")


@dataclass
class _CacheEntry:
    value: Any
    expires_at: float         # monotonic timestamp


class AsyncTTLCache:
    """
    Simple async-safe in-memory TTL cache.

    Parameters
    ----------
    default_ttl : int
        Default time-to-live in seconds.
    """

    def __init__(self, default_ttl: int = 300) -> None:
        self._default_ttl = default_ttl
        self._store: dict[str, _CacheEntry] = {}
        self._locks: dict[str, asyncio.Lock] = {}
        self._global_lock = asyncio.Lock()   # guards creation of per-key locks

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    async def get_or_fetch(
        self,
        key: str,
        fetcher: Callable[[], Awaitable[T]],
        ttl: int | None = None,
    ) -> T:
        """
        Return cached value if fresh, otherwise call ``fetcher()`` and cache
        the result under ``key`` for ``ttl`` seconds.

        Only one concurrent caller wins the fetch; others wait on the same lock
        and then read the freshly cached value (stampede protection).
        """
        effective_ttl = ttl if ttl is not None else self._default_ttl

        # Fast path: check without lock
        entry = self._store.get(key)
        if entry is not None and time.monotonic() < entry.expires_at:
            logger.debug("Cache HIT  key=%s", key)
            return entry.value  # type: ignore[return-value]

        # Slow path: acquire per-key lock to prevent stampedes
        lock = await self._get_lock(key)
        async with lock:
            # Re-check after acquiring lock (another coroutine may have filled it)
            entry = self._store.get(key)
            if entry is not None and time.monotonic() < entry.expires_at:
                logger.debug("Cache HIT (after lock) key=%s", key)
                return entry.value  # type: ignore[return-value]

            logger.debug("Cache MISS key=%s — fetching", key)
            value = await fetcher()
            self._store[key] = _CacheEntry(
                value=value,
                expires_at=time.monotonic() + effective_ttl,
            )
            return value  # type: ignore[return-value]

    def invalidate(self, key: str) -> bool:
        """Remove a single entry from the cache.  Returns True if it existed."""
        removed = self._store.pop(key, None) is not None
        if removed:
            logger.debug("Cache INVALIDATED key=%s", key)
        return removed

    def invalidate_all(self) -> int:
        """Flush the entire cache.  Returns the number of entries removed."""
        count = len(self._store)
        self._store.clear()
        logger.info("Cache flushed (%d entries removed)", count)
        return count

    def stats(self) -> dict[str, Any]:
        """Return a snapshot of current cache state for diagnostics."""
        now = time.monotonic()
        entries = []
        for key, entry in self._store.items():
            ttl_remaining = max(0.0, entry.expires_at - now)
            entries.append({"key": key, "ttl_remaining_s": round(ttl_remaining, 1)})
        return {"entry_count": len(entries), "entries": entries}

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    async def _get_lock(self, key: str) -> asyncio.Lock:
        """Get or create an asyncio.Lock for the given cache key."""
        if key not in self._locks:
            async with self._global_lock:
                if key not in self._locks:
                    self._locks[key] = asyncio.Lock()
        return self._locks[key]


# ---------------------------------------------------------------------------
# Module-level singleton
# ---------------------------------------------------------------------------

# TTL values used by different data categories (seconds)
TTL_MARKET    = 60     # spot price  — refresh every minute
TTL_ONCHAIN   = 300    # on-chain    — refresh every 5 minutes
TTL_MACRO     = 3600   # macro       — refresh every hour
TTL_LIGHTNING = 600    # LN stats    — refresh every 10 minutes
TTL_INTRINSIC = 300    # engine output

app_cache = AsyncTTLCache(default_ttl=TTL_ONCHAIN)
