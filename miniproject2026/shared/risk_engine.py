"""Shared deterministic Risk Engine (frontend + backend import this same module).

Risk score (0-100), level (LOW / MEDIUM / HIGH) and triggered rules come ONLY from
the rules below. The language model never changes them (see SPEC.md section 1).

Method
------
For each metric m in {chla, tss, anomaly, spectral}:
    sub_m = clip((value - watch_m) / (high_m - watch_m), 0, 1)   # 0 below watch, 1 at/above high
    score = sum(weight_m * sub_m) / sum(weight_m) * 100
Level: score >= level_cutoffs.high -> HIGH; >= level_cutoffs.medium -> MEDIUM; else LOW.
Rules: value >= high -> HIGH rule; watch <= value < high -> MODERATE rule.
Thresholds live in risk_thresholds.json and can be overridden at call time.
"""
from __future__ import annotations

import copy
import json
import math
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Mapping, Optional

CONFIG_PATH = Path(__file__).with_name("risk_thresholds.json")
METRICS = ("chla", "tss", "anomaly", "spectral")
LEVELS = ("LOW", "MEDIUM", "HIGH")
METRIC_LABELS = {
    "chla": "Predicted chlorophyll-a",
    "tss": "Predicted TSS",
    "anomaly": "Anomaly score",
    "spectral": "Spectral variation (NDCI/NDTI)",
}


def load_thresholds(path: Optional[Path] = None) -> dict:
    with open(path or CONFIG_PATH, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    validate_thresholds(cfg)
    return cfg


def validate_thresholds(cfg: Mapping[str, Any]) -> None:
    for m in METRICS:
        t = cfg["metrics"][m]
        if not (t["watch"] >= 0 and t["high"] > t["watch"]):
            raise ValueError(f"{m}: need 0 <= watch < high, got {t}")
        if t["weight"] < 0:
            raise ValueError(f"{m}: weight must be >= 0")
    if sum(cfg["metrics"][m]["weight"] for m in METRICS) <= 0:
        raise ValueError("sum of weights must be > 0")
    lc = cfg["level_cutoffs"]
    if not (0 <= lc["medium"] < lc["high"] <= 100):
        raise ValueError(f"level_cutoffs invalid: {lc}")


def apply_overrides(cfg: Mapping[str, Any], *, tss_high: float | None = None,
                    chla_bloom: float | None = None, anomaly_z: float | None = None) -> dict:
    """Return a new config with slider-style overrides.

    Overriding a HIGH threshold rescales its WATCH threshold by the same ratio,
    so the WATCH/HIGH relationship stays consistent. Anomaly slider sets WATCH
    (HIGH = 2 x WATCH). The logic in compute_risk() is untouched.
    """
    out = copy.deepcopy(dict(cfg))
    m = out["metrics"]
    if tss_high is not None:
        ratio = m["tss"]["watch"] / m["tss"]["high"]
        m["tss"]["high"] = float(tss_high)
        m["tss"]["watch"] = float(tss_high) * ratio
    if chla_bloom is not None:
        ratio = m["chla"]["watch"] / m["chla"]["high"]
        m["chla"]["high"] = float(chla_bloom)
        m["chla"]["watch"] = float(chla_bloom) * ratio
    if anomaly_z is not None:
        m["anomaly"]["watch"] = float(anomaly_z)
        m["anomaly"]["high"] = float(anomaly_z) * 2.0
        m["spectral"]["watch"] = float(anomaly_z)
        m["spectral"]["high"] = float(anomaly_z) * 2.0
    validate_thresholds(out)
    return out


@dataclass
class TriggeredRule:
    rule_id: str
    metric: str
    severity: str          # "MODERATE" | "HIGH"
    value: float
    threshold: float
    unit: str
    message: str


@dataclass
class RiskResult:
    score: float
    level: str
    triggered_rules: list[TriggeredRule] = field(default_factory=list)
    components: dict[str, dict] = field(default_factory=dict)
    thresholds_used: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        d = asdict(self)
        return d


def _clean(v: Any) -> Optional[float]:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _sub_score(value: float, watch: float, high: float) -> float:
    return min(1.0, max(0.0, (value - watch) / (high - watch)))


def spectral_variation(ndci: float | None, ndti: float | None,
                       hist_ndci: list[float], hist_ndti: list[float]) -> float:
    """Max one-sided robust z of NDCI / NDTI vs the lake's own history (0 if <3 history points)."""
    def rz(x, hist):
        h = [v for v in hist if _clean(v) is not None]
        if x is None or len(h) < 3:
            return 0.0
        h_sorted = sorted(h)
        med = h_sorted[len(h_sorted) // 2] if len(h_sorted) % 2 else 0.5 * (h_sorted[len(h_sorted) // 2 - 1] + h_sorted[len(h_sorted) // 2])
        dev = sorted(abs(v - med) for v in h)
        mad = dev[len(dev) // 2] if len(dev) % 2 else 0.5 * (dev[len(dev) // 2 - 1] + dev[len(dev) // 2])
        eps = 0.02  # same stability floor as the anomaly notebook (03b)
        return max(0.0, 0.6745 * (x - med) / max(mad, eps))
    return max(rz(_clean(ndci), hist_ndci), rz(_clean(ndti), hist_ndti))


def compute_risk(*, pred_chla: float | None, pred_tss: float | None,
                 anomaly_score: float | None, spectral_var: float | None = 0.0,
                 thresholds: Optional[Mapping[str, Any]] = None) -> RiskResult:
    """Deterministic risk assessment. Missing values (None/NaN) contribute 0 and trigger nothing."""
    cfg = dict(thresholds) if thresholds is not None else load_thresholds()
    validate_thresholds(cfg)
    values = {"chla": _clean(pred_chla), "tss": _clean(pred_tss),
              "anomaly": _clean(anomaly_score), "spectral": _clean(spectral_var)}
    total_w = sum(cfg["metrics"][m]["weight"] for m in METRICS)
    score_acc = 0.0
    rules: list[TriggeredRule] = []
    comps: dict[str, dict] = {}
    for m in METRICS:
        t = cfg["metrics"][m]
        v = values[m]
        sub = 0.0 if v is None else _sub_score(v, t["watch"], t["high"])
        score_acc += t["weight"] * sub
        comps[m] = {"value": v, "watch": t["watch"], "high": t["high"], "unit": t["unit"],
                    "weight": t["weight"], "sub_score": round(sub, 4)}
        if v is None:
            continue
        label = METRIC_LABELS[m]
        if v >= t["high"]:
            rules.append(TriggeredRule(f"{m.upper()}_HIGH", m, "HIGH", v, t["high"], t["unit"],
                                       f"{label} {v:.2f} {t['unit']} >= high threshold {t['high']:.2f}"))
        elif v >= t["watch"]:
            rules.append(TriggeredRule(f"{m.upper()}_MODERATE", m, "MODERATE", v, t["watch"], t["unit"],
                                       f"{label} {v:.2f} {t['unit']} >= watch threshold {t['watch']:.2f}"))
    score = round(100.0 * score_acc / total_w, 1)
    lc = cfg["level_cutoffs"]
    level = "HIGH" if score >= lc["high"] else "MEDIUM" if score >= lc["medium"] else "LOW"
    return RiskResult(score=score, level=level, triggered_rules=rules, components=comps,
                      thresholds_used={m: {"watch": cfg["metrics"][m]["watch"], "high": cfg["metrics"][m]["high"]}
                                       for m in METRICS} | {"level_cutoffs": lc})
