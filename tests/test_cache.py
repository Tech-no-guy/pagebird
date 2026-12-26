"""Tests for SelectorCache persistence and lookup."""

from pathlib import Path

from aibrowse.cache import SelectorCache


def test_cache_set_get_and_persist(tmp_path: Path) -> None:
    cache_file = tmp_path / "cache.json"
    cache = SelectorCache(cache_file)

    assert cache.get("example.com", "click", "sign in button") is None
    cache.set("example.com", "click", "sign in button", "#login-btn")
    assert len(cache) == 1

    # Reload from disk to verify persistence.
    reloaded = SelectorCache(cache_file)
    assert reloaded.get("example.com", "click", "sign in button") == "#login-btn"
    assert reloaded.get("other.com", "click", "sign in button") is None


def test_cache_delete_and_clear(tmp_path: Path) -> None:
    cache_file = tmp_path / "cache.json"
    cache = SelectorCache(cache_file)
    cache.set("example.com", "fill", "search", "input[name='q']")

    assert cache.delete("example.com", "fill", "search") is True
    assert cache.delete("example.com", "fill", "search") is False
    assert len(cache) == 0

    cache.set("example.com", "click", "ok", "#ok")
    cache.clear()
    assert len(cache) == 0
    assert not cache_file.exists()


def test_cache_handles_corrupt_json(tmp_path: Path) -> None:
    cache_file = tmp_path / "bad.json"
    cache_file.write_text("{not valid json", encoding="utf-8")
    cache = SelectorCache(cache_file)
    assert len(cache) == 0
