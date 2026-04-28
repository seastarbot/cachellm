"""Tests for storage.py — cache storage backends."""

import pytest
import tempfile
import os
from cachellm.storage import InMemoryStorage, SQLiteStorage


class TestInMemoryStorage:
    def test_set_and_get(self):
        s = InMemoryStorage()
        s.set("k1", {"response": "hello"})
        assert s.get("k1") == {"response": "hello"}

    def test_get_missing(self):
        s = InMemoryStorage()
        assert s.get("nope") is None

    def test_delete(self):
        s = InMemoryStorage()
        s.set("k1", "val")
        assert s.delete("k1") is True
        assert s.get("k1") is None
        assert s.delete("k1") is False

    def test_clear(self):
        s = InMemoryStorage()
        s.set("a", 1)
        s.set("b", 2)
        assert s.clear() == 2
        assert s.size() == 0

    def test_size(self):
        s = InMemoryStorage()
        assert s.size() == 0
        s.set("a", 1)
        s.set("b", 2)
        assert s.size() == 2

    def test_keys(self):
        s = InMemoryStorage()
        s.set("b", 2)
        s.set("a", 1)
        keys = s.keys()
        assert "a" in keys
        assert "b" in keys

    def test_lru_eviction(self):
        s = InMemoryStorage(max_size=3)
        s.set("a", 1)
        s.set("b", 2)
        s.set("c", 3)
        s.set("d", 4)  # should evict "a"
        assert s.size() == 3
        assert s.get("a") is None
        assert s.get("d") == 4

    def test_lru_order_updated_on_get(self):
        s = InMemoryStorage(max_size=3)
        s.set("a", 1)
        s.set("b", 2)
        s.set("c", 3)
        s.get("a")  # touch "a"
        s.set("d", 4)  # should evict "b" now
        assert s.get("a") == 1
        assert s.get("b") is None

    def test_update_existing(self):
        s = InMemoryStorage()
        s.set("k", "old")
        s.set("k", "new")
        assert s.get("k") == "new"
        assert s.size() == 1

    def test_cleanup_expired(self):
        import time
        s = InMemoryStorage()
        s.set("a", 1)
        time.sleep(0.01)
        count = s.cleanup_expired(ttl=0.001)
        assert count == 1
        assert s.size() == 0


class TestSQLiteStorage:
    def _make(self):
        fd, path = tempfile.mkstemp(suffix=".db")
        os.close(fd)
        return SQLiteStorage(db_path=path), path

    def test_set_and_get(self):
        s, path = self._make()
        s.set("k1", {"response": "hello"})
        assert s.get("k1") == {"response": "hello"}
        s.close()
        os.unlink(path)

    def test_get_missing(self):
        s, path = self._make()
        assert s.get("nope") is None
        s.close()
        os.unlink(path)

    def test_delete(self):
        s, path = self._make()
        s.set("k1", "val")
        assert s.delete("k1") is True
        assert s.get("k1") is None
        s.close()
        os.unlink(path)

    def test_clear(self):
        s, path = self._make()
        s.set("a", 1)
        s.set("b", 2)
        assert s.clear() == 2
        assert s.size() == 0
        s.close()
        os.unlink(path)

    def test_size(self):
        s, path = self._make()
        s.set("a", 1)
        s.set("b", 2)
        assert s.size() == 2
        s.close()
        os.unlink(path)

    def test_keys(self):
        s, path = self._make()
        s.set("b", 2)
        s.set("a", 1)
        keys = s.keys()
        assert "a" in keys
        assert "b" in keys
        s.close()
        os.unlink(path)

    def test_lru_eviction(self):
        fd, path = tempfile.mkstemp(suffix=".db")
        os.close(fd)
        s = SQLiteStorage(db_path=path, max_size=3)
        s.set("a", 1)
        s.set("b", 2)
        s.set("c", 3)
        s.set("d", 4)
        assert s.size() == 3
        s.close()
        os.unlink(path)

    def test_persistence(self):
        fd, path = tempfile.mkstemp(suffix=".db")
        os.close(fd)
        s1 = SQLiteStorage(db_path=path)
        s1.set("persist", "yes")
        s1.close()
        # Reopen
        s2 = SQLiteStorage(db_path=path)
        assert s2.get("persist") == "yes"
        s2.close()
        os.unlink(path)
