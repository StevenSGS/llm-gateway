"""The model catalogue served at /v1/models.

Two sources, in order: the ids listed in the config, and the ids the backend
reports. The config wins so a name can be advertised before the backend has the
model loaded, which is what lets a client pick a model and trigger the load.
"""

from __future__ import annotations

import time


def public_id(name, mapping=None):
    """Reverse lookup: backend id to the name clients asked for."""
    mapping = mapping or {}
    for alias, target in mapping.items():
        if target == name:
            return alias
    return name


def entries(config, backend_models=None):
    ids = list(config.models.catalog)
    seen = set(ids)

    for alias in config.models.map:
        if alias not in seen:
            ids.append(alias)
            seen.add(alias)

    for item in backend_models or []:
        raw = item.get("id") if isinstance(item, dict) else item
        if not raw or not isinstance(raw, str):
            continue
        name = public_id(raw, config.models.map)
        if name not in seen:
            ids.append(name)
            seen.add(name)

    if not ids:
        ids = [config.models.default]

    created = int(time.time())
    return [
        {
            "id": name,
            "object": "model",
            "created": created,
            "owned_by": "llm-gateway",
        }
        for name in ids
    ]


def listing(config, backend_models=None):
    return {"object": "list", "data": entries(config, backend_models)}


def resolve(requested, config):
    """Model name from the client to the id the backend knows."""
    if not requested:
        return config.models.map.get(config.models.default, config.models.default)
    if requested in config.models.map:
        return config.models.map[requested]
    return requested


def known(requested, config, backend_models=None):
    """Whether a name is advertised. Used only when models.strict is set."""
    if not config.models.strict:
        return True
    available = {entry["id"] for entry in entries(config, backend_models)}
    return requested in available or requested in config.models.map


def backend_ids(backend_models):
    ids = []
    for item in backend_models or []:
        raw = item.get("id") if isinstance(item, dict) else item
        if isinstance(raw, str) and raw:
            ids.append(raw)
    return ids
