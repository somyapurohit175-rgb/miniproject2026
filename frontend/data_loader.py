"""Pure frontend helpers for water-body search, overlay normalization, and patch-frame extraction.

All dataset, GeoJSON boundary, NPZ patch, model inference, and evaluation loading
is handled exclusively by the FastAPI backend via `frontend.api_client`.
"""

from __future__ import annotations

from difflib import SequenceMatcher
import math
import re
from typing import Any

import numpy as np


def _damerau_levenshtein(a: str, b: str) -> int:
    """Compute Damerau-Levenshtein edit distance for short typo-tolerant matching."""
    la, lb = len(a), len(b)
    if la == 0:
        return lb
    if lb == 0:
        return la
    dp = [[0] * (lb + 1) for _ in range(la + 1)]
    for i in range(la + 1):
        dp[i][0] = i
    for j in range(lb + 1):
        dp[0][j] = j
    for i in range(1, la + 1):
        for j in range(1, lb + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)
            if i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                dp[i][j] = min(dp[i][j], dp[i - 2][j - 2] + cost)
    return dp[la][lb]


def search_sites(registry: dict[str, dict[str, Any]], query: str) -> tuple[list[str], str]:
    """Search sites case-insensitively with partial and typo-tolerant matching.

    Returns `(matched_site_ids, match_mode)` where `match_mode` is one of:
    `"all"`, `"exact_or_partial"`, `"fuzzy"`, or `"none"`.
    """
    all_ids = list(registry.keys())
    q = (query or "").strip().lower()
    if not q:
        return all_ids, "all"

    q_norm = re.sub(r"[^a-z0-9]+", " ", q).strip()
    q_tokens = [t for t in q_norm.split() if t]
    if not q_tokens:
        return all_ids, "all"

    exact_or_partial: list[str] = []
    for sid, meta in registry.items():
        haystack = " ".join(
            [
                sid.lower(),
                str(meta.get("lake_name") or "").lower(),
                str(meta.get("city") or "").lower(),
                str(meta.get("site_type") or "").lower(),
            ]
        )
        hay_norm = re.sub(r"[^a-z0-9]+", " ", haystack).strip()
        if q in haystack or q_norm in hay_norm or all(tok in hay_norm for tok in q_tokens):
            exact_or_partial.append(sid)

    if exact_or_partial:
        return exact_or_partial, "exact_or_partial"

    scored: list[tuple[float, str]] = []
    for sid, meta in registry.items():
        field_text = " ".join(
            [
                sid.lower(),
                str(meta.get("lake_name") or "").lower(),
                str(meta.get("city") or "").lower(),
            ]
        )
        words = [w for w in re.sub(r"[^a-z0-9]+", " ", field_text).split() if len(w) >= 2]
        if not words:
            continue

        token_scores: list[float] = []
        for q_tok in q_tokens:
            best_tok = 0.0
            for w in words:
                if q_tok in w or w in q_tok:
                    best_tok = max(best_tok, 0.95)
                    continue
                ratio = SequenceMatcher(None, q_tok, w).ratio()
                if len(q_tok) >= 4 and len(w) >= 4:
                    dist = _damerau_levenshtein(q_tok, w)
                    max_dist = 1 if min(len(q_tok), len(w)) <= 5 else 2
                    if dist <= max_dist:
                        ratio = max(ratio, 1.0 - dist / max(len(q_tok), len(w)))
                if len(q_tok) >= 4 and len(w) >= 4:
                    prefix_ratio = SequenceMatcher(None, q_tok, w[: len(q_tok) + 1]).ratio()
                    ratio = max(ratio, prefix_ratio)
                best_tok = max(best_tok, ratio)
            token_scores.append(best_tok)

        avg_score = sum(token_scores) / len(token_scores)
        if min(token_scores) >= 0.66 and avg_score >= 0.70:
            scored.append((avg_score, sid))

    if scored:
        scored.sort(key=lambda pair: (-pair[0], pair[1]))
        return [sid for _, sid in scored], "fuzzy"

    return [], "none"


def normalize_overlay_layer_key(layer_name: str) -> str:
    """Map UI overlay labels (e.g. 'NDWI Water Mask') to canonical layer keys."""
    low = (layer_name or "").strip().lower()
    if low.startswith("ndwi"):
        return "NDWI"
    if low.startswith("ndci"):
        return "NDCI"
    if low.startswith("ndti"):
        return "NDTI"
    return "Hotspot Risk"


def extract_patch_layer_from_frame(
    frame: np.ndarray,
    channels: list[str],
    bounds: list[float],
    observation_date: str,
    layer_name: str,
) -> dict[str, Any] | None:
    """Extract a 64x64 spectral grid dict from an in-memory `(9, 64, 64)` frame."""
    canonical = normalize_overlay_layer_key(layer_name)
    if canonical not in ("NDWI", "NDCI", "NDTI"):
        return None
    if len(bounds) != 4 or not all(math.isfinite(b) for b in bounds):
        return None

    ch_map = {name: i for i, name in enumerate(channels)}
    if "water_mask" not in ch_map:
        return None
    water_mask = frame[ch_map["water_mask"]] > 0.5

    if canonical == "NDWI":
        nir_key = "B8A" if "B8A" in ch_map else ("B08" if "B08" in ch_map else None)
        if "B03" not in ch_map or nir_key is None:
            return None
        b03 = frame[ch_map["B03"]].astype(np.float32)
        nir = frame[ch_map[nir_key]].astype(np.float32)
        denom = b03 + nir
        with np.errstate(divide="ignore", invalid="ignore"):
            grid = np.where(np.abs(denom) > 1e-6, (b03 - nir) / denom, np.nan)
        vmin, vmax = -0.2, 0.6
    elif canonical == "NDCI":
        if "NDCI" in ch_map:
            grid = frame[ch_map["NDCI"]].astype(np.float32)
        elif "B05" in ch_map and "B04" in ch_map:
            b05 = frame[ch_map["B05"]].astype(np.float32)
            b04 = frame[ch_map["B04"]].astype(np.float32)
            denom = b05 + b04
            with np.errstate(divide="ignore", invalid="ignore"):
                grid = np.where(np.abs(denom) > 1e-6, (b05 - b04) / denom, np.nan)
        else:
            return None
        vmin, vmax = -0.2, 0.5
    else:  # NDTI
        if "NDTI" in ch_map:
            grid = frame[ch_map["NDTI"]].astype(np.float32)
        elif "B04" in ch_map and "B03" in ch_map:
            b04 = frame[ch_map["B04"]].astype(np.float32)
            b03 = frame[ch_map["B03"]].astype(np.float32)
            denom = b04 + b03
            with np.errstate(divide="ignore", invalid="ignore"):
                grid = np.where(np.abs(denom) > 1e-6, (b04 - b03) / denom, np.nan)
        else:
            return None
        vmin, vmax = -0.3, 0.4

    return {
        "grid": grid,
        "water_mask": water_mask,
        "bounds": bounds,
        "vmin": vmin,
        "vmax": vmax,
        "date": observation_date,
    }
