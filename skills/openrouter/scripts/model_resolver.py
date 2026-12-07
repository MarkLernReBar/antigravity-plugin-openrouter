#!/usr/bin/env python3
"""Smart OpenRouter model slug resolver with 15-minute local catalog cache.

Allows callers to pass exact slugs (`deepseek/deepseek-v4.1-flash-1017`),
rolling `~` aliases (`~deepseek/deepseek-flash-latest`), natural names
(`"deepseek flash latest"`, `"kimi k3.1 pro"`, `"glm 5.3"`, `"gpt-6 luna"`),
or omit the model altogether (falling back to `${PLUGIN_DATA}/config.json`
`defaultModel` or `deepseek/deepseek-v4.1-flash-1017`).
"""

from __future__ import annotations

import json
import logging
import pathlib
import re
import time
import urllib.error
import urllib.request
from typing import Any

from trace_store import default_data_dir

logger = logging.getLogger(__name__)

MODELS_API_URL = "https://openrouter.ai/api/v1/models"
CACHE_TTL_SEC = 900  # 15 minutes
FALLBACK_DEFAULT_MODEL = "deepseek/deepseek-v4.1-flash-1017"

# Fast deterministic shortcuts for common natural phrases
COMMON_ALIASES: dict[str, str] = {
    "default": "",
    "deepseek flash": "deepseek/deepseek-v4.1-flash-1017",
    "deepseek flash latest": "deepseek/deepseek-v4.1-flash-1017",
    "~deepseek/deepseek-flash-latest": "deepseek/deepseek-v4.1-flash-1017",
    "deepseek v4.1 flash": "deepseek/deepseek-v4.1-flash-1017",
    "deepseek pro": "~deepseek/deepseek-pro-latest",
    "deepseek pro latest": "~deepseek/deepseek-pro-latest",
}


def get_default_model(data_dir: pathlib.Path | None = None) -> str:
    cfg_path = (data_dir or default_data_dir()) / "config.json"
    if cfg_path.exists():
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            dm = str(cfg.get("defaultModel") or "").strip()
            if dm:
                return dm
        except (OSError, json.JSONDecodeError, ValueError):
            logger.debug("Ignoring unreadable model config %s", cfg_path, exc_info=True)
    return FALLBACK_DEFAULT_MODEL


def set_default_model(slug: str, data_dir: pathlib.Path | None = None) -> str:
    base = data_dir or default_data_dir()
    base.mkdir(parents=True, exist_ok=True)
    cfg_path = base / "config.json"
    cfg: dict[str, Any] = {}
    if cfg_path.exists():
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, ValueError):
            cfg = {}
    cfg["defaultModel"] = slug.strip()
    cfg_path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    return cfg["defaultModel"]


def _load_catalog(api_key: str, data_dir: pathlib.Path | None = None) -> list[dict[str, Any]]:
    base = data_dir or default_data_dir()
    base.mkdir(parents=True, exist_ok=True)
    cache_path = base / "models_cache.json"
    if cache_path.exists() and (time.time() - cache_path.stat().st_mtime) < CACHE_TTL_SEC:
        try:
            return json.loads(cache_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, ValueError):
            logger.debug("Ignoring corrupt models cache %s", cache_path, exc_info=True)
    try:
        req = urllib.request.Request(
            MODELS_API_URL,
            headers={
                "Authorization": f"Bearer {api_key}",
                "User-Agent": "Antigravity-OpenRouter/1.3",
            },
        )
        with urllib.request.urlopen(req, timeout=8) as resp:
            items = json.loads(resp.read().decode("utf-8")).get("data") or []
        if items:
            cache_path.write_text(json.dumps(items), encoding="utf-8")
        return items
    except (OSError, urllib.error.URLError, json.JSONDecodeError, ValueError):
        if cache_path.exists():
            try:
                return json.loads(cache_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError, ValueError):
                logger.debug("Ignoring stale fallback cache %s", cache_path, exc_info=True)
        return []


def resolve_model_slug(raw: str | None, api_key: str, data_dir: pathlib.Path | None = None) -> str:
    cleaned = (raw or "").strip()
    if not cleaned or cleaned.lower() == "default":
        return get_default_model(data_dir)

    # Preserve variant suffix like :online, :nitro, :floor, :free
    suffix = ""
    if ":" in cleaned and "/" in cleaned:
        base_part, cand_suffix = cleaned.rsplit(":", 1)
        if cand_suffix in {"online", "nitro", "floor", "free", "extended", "thinking"}:
            cleaned = base_part
            suffix = f":{cand_suffix}"

    norm_key = re.sub(r"\s+", " ", cleaned.lower()).strip()
    if norm_key in COMMON_ALIASES:
        mapped = COMMON_ALIASES[norm_key] or get_default_model(data_dir)
        return mapped + suffix

    # If it already looks like an exact author/slug (or ~author/slug), trust it directly
    if "/" in cleaned and " " not in cleaned:
        return cleaned + suffix

    # Fuzzy match against live OpenRouter catalog
    catalog = _load_catalog(api_key, data_dir)
    if not catalog:
        return get_default_model(data_dir) + suffix

    tokens = [t for t in re.split(r"[^a-z0-9.]+", norm_key) if t and t != "latest"]
    if not tokens:
        return get_default_model(data_dir) + suffix

    scored: list[tuple[float, int, str]] = []
    for item in catalog:
        mid = str(item.get("id") or "")
        mname = str(item.get("name") or "")
        hay = f"{mid} {mname}".lower()
        hits = sum(1 for t in tokens if t in hay)
        if hits == 0:
            continue
        ratio = hits / len(tokens)
        if ratio < 0.6:
            continue
        # Bonus if all tokens hit id directly and non-batch
        bonus = 0.25 if all(t in mid.lower() for t in tokens) else 0.0
        if ":batch" in mid or ":free" in mid:
            bonus -= 0.2
        created = int(item.get("created") or 0)
        scored.append((ratio + bonus, created, mid))

    if not scored:
        return get_default_model(data_dir) + suffix
    scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
    return scored[0][2] + suffix
