"""
Cache storage backends.

Provides in-memory LRU storage and optional SQLite persistence.
Both backends implement the same interface for seamless switching.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Protocol


@dataclass
class CacheEntry:
    """A single cached response entry."""

    key: str
    value: Any
    created_at: float
    last_accessed: float
    token_count: int = 0
    model: str = ""
    cost_saved: float = 0.0

    def is_expired(self, ttl: float) -> bool:
        """Check if this entry has exceeded its TTL."""
        return (time.time() - self.created_at) > ttl


class StorageBackend(Protocol):
    """Protocol for cache storage backends."""

    def get(self, key: str) -> Any | None: ...
    def set(self, key: str, value: Any, *, token_count: int = 0, model: str = "", cost_saved: float = 0.0) -> None: ...
    def delete(self, key: str) -> bool: ...
    def clear(self) -> int: ...
    def size(self) -> int: ...
    def keys(self) -> list[str]: ...
    def cleanup_expired(self, ttl: float) -> int: ...


class InMemoryStorage:
    """Thread-safe in-memory LRU cache with TTL support.

    Uses an OrderedDict for O(1) LRU eviction. Default capacity is
    10,000 entries consuming roughly < 50MB for typical LLM responses.

    Args:
        max_size: Maximum number of cached entries.
    """

    def __init__(self, max_size: int = 10_000) -> None:
        self._max_size = max_size
        self._cache: OrderedDict[str, CacheEntry] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key: str) -> Any | None:
        """Retrieve a cached value by key, moving it to the end (most recent)."""
        with self._lock:
            entry = self._cache.get(key)
            if entry is None:
                return None
            # Move to end for LRU ordering
            self._cache.move_to_end(key)
            entry.last_accessed = time.time()
            return entry.value

    def set(
        self,
        key: str,
        value: Any,
        *,
        token_count: int = 0,
        model: str = "",
        cost_saved: float = 0.0,
    ) -> None:
        """Insert or update a cache entry, evicting LRU entries if needed."""
        with self._lock:
            now = time.time()
            if key in self._cache:
                # Update existing entry
                entry = self._cache[key]
                entry.value = value
                entry.last_accessed = now
                entry.token_count = token_count
                entry.model = model
                entry.cost_saved = cost_saved
                self._cache.move_to_end(key)
            else:
                # Evict if at capacity
                while len(self._cache) >= self._max_size:
                    self._cache.popitem(last=False)
                self._cache[key] = CacheEntry(
                    key=key,
                    value=value,
                    created_at=now,
                    last_accessed=now,
                    token_count=token_count,
                    model=model,
                    cost_saved=cost_saved,
                )

    def delete(self, key: str) -> bool:
        """Remove a cache entry. Returns True if the key existed."""
        with self._lock:
            if key in self._cache:
                del self._cache[key]
                return True
            return False

    def clear(self) -> int:
        """Remove all cache entries. Returns the number of entries removed."""
        with self._lock:
            count = len(self._cache)
            self._cache.clear()
            return count

    def size(self) -> int:
        """Return the current number of cached entries."""
        with self._lock:
            return len(self._cache)

    def keys(self) -> list[str]:
        """Return all cache keys (oldest first)."""
        with self._lock:
            return list(self._cache.keys())

    def cleanup_expired(self, ttl: float) -> int:
        """Remove all expired entries. Returns the number of entries removed."""
        with self._lock:
            now = time.time()
            expired_keys = [
                key for key, entry in self._cache.items()
                if (now - entry.created_at) > ttl
            ]
            for key in expired_keys:
                del self._cache[key]
            return len(expired_keys)

    def get_all_entries(self) -> list[CacheEntry]:
        """Return all cache entries (for stats/debugging)."""
        with self._lock:
            return list(self._cache.values())


class SQLiteStorage:
    """SQLite-backed persistent cache storage.

    Stores cache entries in a SQLite database for persistence across
    process restarts. Suitable for single-process deployments.

    Args:
        db_path: Path to the SQLite database file.
        max_size: Maximum number of cached entries.
    """

    def __init__(self, db_path: str = ".cachellm.db", max_size: int = 10_000) -> None:
        self._db_path = db_path
        self._max_size = max_size
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("""
            CREATE TABLE IF NOT EXISTS cache (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL,
                created_at REAL NOT NULL,
                last_accessed REAL NOT NULL,
                token_count INTEGER DEFAULT 0,
                model TEXT DEFAULT '',
                cost_saved REAL DEFAULT 0.0
            )
        """)
        self._conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_created_at ON cache(created_at)
        """)
        self._conn.commit()

    def get(self, key: str) -> Any | None:
        """Retrieve a cached value by key."""
        with self._lock:
            row = self._conn.execute(
                "SELECT value, created_at, last_accessed, token_count, model, cost_saved "
                "FROM cache WHERE key = ?",
                (key,),
            ).fetchone()
            if row is None:
                return None
            # Update last_accessed
            self._conn.execute(
                "UPDATE cache SET last_accessed = ? WHERE key = ?",
                (time.time(), key),
            )
            self._conn.commit()
            return json.loads(row[0])

    def set(
        self,
        key: str,
        value: Any,
        *,
        token_count: int = 0,
        model: str = "",
        cost_saved: float = 0.0,
    ) -> None:
        """Insert or update a cache entry."""
        with self._lock:
            now = time.time()
            serialized = json.dumps(value, ensure_ascii=False)
            # Check if at capacity and need eviction
            count = self._conn.execute("SELECT COUNT(*) FROM cache").fetchone()[0]
            if count >= self._max_size and key not in (
                r[0] for r in self._conn.execute("SELECT key FROM cache").fetchall()
            ):
                # Evict oldest entry
                self._conn.execute(
                    "DELETE FROM cache WHERE key = ("
                    "  SELECT key FROM cache ORDER BY last_accessed ASC LIMIT 1"
                    ")"
                )
            self._conn.execute(
                "INSERT OR REPLACE INTO cache "
                "(key, value, created_at, last_accessed, token_count, model, cost_saved) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (key, serialized, now, now, token_count, model, cost_saved),
            )
            self._conn.commit()

    def delete(self, key: str) -> bool:
        """Remove a cache entry."""
        with self._lock:
            cursor = self._conn.execute("DELETE FROM cache WHERE key = ?", (key,))
            self._conn.commit()
            return cursor.rowcount > 0

    def clear(self) -> int:
        """Remove all cache entries."""
        with self._lock:
            count = self._conn.execute("SELECT COUNT(*) FROM cache").fetchone()[0]
            self._conn.execute("DELETE FROM cache")
            self._conn.commit()
            return count

    def size(self) -> int:
        """Return the current number of cached entries."""
        with self._lock:
            return self._conn.execute("SELECT COUNT(*) FROM cache").fetchone()[0]

    def keys(self) -> list[str]:
        """Return all cache keys."""
        with self._lock:
            return [r[0] for r in self._conn.execute("SELECT key FROM cache ORDER BY created_at").fetchall()]

    def cleanup_expired(self, ttl: float) -> int:
        """Remove all expired entries."""
        with self._lock:
            cutoff = time.time() - ttl
            cursor = self._conn.execute("DELETE FROM cache WHERE created_at < ?", (cutoff,))
            self._conn.commit()
            return cursor.rowcount

    def get_all_entries(self) -> list[CacheEntry]:
        """Return all cache entries."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT key, value, created_at, last_accessed, token_count, model, cost_saved "
                "FROM cache"
            ).fetchall()
            return [
                CacheEntry(
                    key=r[0],
                    value=json.loads(r[1]),
                    created_at=r[2],
                    last_accessed=r[3],
                    token_count=r[4],
                    model=r[5],
                    cost_saved=r[6],
                )
                for r in rows
            ]

    def close(self) -> None:
        """Close the SQLite connection."""
        with self._lock:
            self._conn.close()
