"""Thread-safe local JSON cache for self-healed CSS selectors."""

from __future__ import annotations

import hashlib
import json
import threading
from pathlib import Path


class SelectorCache:
    """Persist healed selectors keyed by (domain, action, intent)."""

    def __init__(self, path: str | Path = ".pagebird_cache.json") -> None:
        self.path = Path(path)
        self._lock = threading.Lock()
        self._entries: dict[str, str] = {}
        self._load()

    @staticmethod
    def make_key(domain: str, action: str, target: str) -> str:
        raw = f"{domain.lower().strip()}|{action.lower().strip()}|{target.strip()}"
        digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]
        return f"{domain.lower().strip()}:{action.lower().strip()}:{digest}"

    def _load(self) -> None:
        if not self.path.exists():
            return
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                self._entries = {str(k): str(v) for k, v in data.items()}
        except (OSError, json.JSONDecodeError):
            self._entries = {}

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        tmp.write_text(json.dumps(self._entries, indent=2, sort_keys=True), encoding="utf-8")
        tmp.replace(self.path)

    def get(self, domain: str, action: str, target: str) -> str | None:
        key = self.make_key(domain, action, target)
        with self._lock:
            return self._entries.get(key)

    def set(self, domain: str, action: str, target: str, selector: str) -> None:
        key = self.make_key(domain, action, target)
        with self._lock:
            self._entries[key] = selector
            self._save()

    def delete(self, domain: str, action: str, target: str) -> bool:
        key = self.make_key(domain, action, target)
        with self._lock:
            removed = self._entries.pop(key, None) is not None
            if removed:
                self._save()
            return removed

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            if self.path.exists():
                self.path.unlink()

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)
