from __future__ import annotations

import hashlib
import json
from typing import Any


def digest(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()


def thread_id(request) -> str:
    cfg = getattr(request.runtime, "config", None) or {}
    return str((cfg.get("configurable") or {}).get("thread_id", "no-thread"))


def store_of(request):
    store = getattr(request.runtime, "store", None)
    if store is None:
        raise RuntimeError("hitl_receipts needs a LangGraph store: create_agent(..., store=InMemoryStore()) "
                           "or a persistent store in production")
    return store
