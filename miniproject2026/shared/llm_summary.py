"""3-tier guardrailed AI incident summarizer.

Tier 1: local Ollama (qwen2.5:3b)  -> generated_by = "ollama"
Tier 2: cloud API (Groq or Gemini)  -> generated_by = "cloud_api"
Tier 3: deterministic template      -> generated_by = "deterministic_template"

The LLM only *explains* values already computed by shared.risk_engine. Every LLM
output goes through validate_and_sanitize_summary(); anything that changes the risk
level, invents numbers, fakes confidence, or makes definitive claims is rejected and
the next tier is tried. The template tier always succeeds.
"""
from __future__ import annotations

import json
import os
import re
from typing import Any, Literal, Mapping, Optional

import requests
from pydantic import BaseModel, Field, field_validator

RiskLevel = Literal["LOW", "MEDIUM", "HIGH"]
SOURCES = ("ollama", "cloud_api", "deterministic_template")
SOURCE_LABELS = {"ollama": "Local SLM: Ollama", "cloud_api": "Cloud LLM API",
                 "deterministic_template": "Verified Rule Template"}

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:3b")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")      # verify current model names in the Groq console
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")       # verify current model names in AI Studio
TIMEOUT_S = float(os.getenv("LLM_TIMEOUT_S", "45"))


class IncidentSummary(BaseModel):
    event_type: str = Field(min_length=3, max_length=120)
    risk_level: RiskLevel
    affected_location: str = Field(min_length=2, max_length=120)
    supporting_observations: list[str] = Field(min_length=2, max_length=4)
    recommended_action: str = Field(min_length=10, max_length=500)
    generated_by: Literal["ollama", "cloud_api", "deterministic_template"]

    @field_validator("supporting_observations")
    @classmethod
    def _non_empty(cls, v):
        if any(not s.strip() for s in v):
            raise ValueError("empty observation")
        return v


class SummaryValidationError(ValueError):
    pass


# ----------------------------------------------------------------------------- validation
_DATE_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
_NUM_RE = re.compile(r"(?<![A-Za-z0-9_\-.])-?\d+(?:\.\d+)?(?![A-Za-z0-9_])", re.ASCII)
_PCT_RE = re.compile(r"\d+(?:\.\d+)?\s*%")
_CONF_RE = re.compile(r"\bconfidence\b|\bprobability\b|\blikelihood of\b", re.I)
_FORBIDDEN = [
    r"\blaboratory[- ]confirmed\b", r"\blab[- ]confirmed\b", r"\bconfirmed\b", r"\bproven\b",
    r"\bdefinitely\b", r"\bundoubtedly\b", r"\bcertainly\b", r"\bwithout (a )?doubt\b",
    r"\bcaused by (illegal|industrial|sewage|dumping|effluent)",
    r"\billegal (dumping|discharge)\s+(has|was|is|occurred|detected|confirmed)",
    r"\b(illegal )?dumping (has|was) (occurred|detected|confirmed)",
]
_NEGATION = re.compile(r"(\bnot\b|\bno\b|\bwithout\b|\bun)[\w\s,-]{0,25}$", re.I)


def _allowed_numbers(v: Mapping[str, Any]) -> list[float]:
    nums: list[float] = []

    def add(x):
        try:
            f = float(x)
            if f == f and abs(f) != float("inf"):
                nums.append(f)
        except (TypeError, ValueError):
            pass

    for k in ("pred_tss", "pred_chla", "anomaly_score", "ndti", "ndci", "ndwi", "water_pixel_count",
              "risk_score", "cloud_cover", "n_hotspots"):
        add(v.get(k))
    for r in v.get("triggered_rules", []) or []:
        add(r.get("value")); add(r.get("threshold"))
    for h in v.get("hotspots", []) or []:
        for k in ("lat", "lon", "severity", "ndti", "ndci", "peak_ndti", "peak_ndci"):
            add(h.get(k))
    add(len(v.get("triggered_rules", []) or []))
    add(len(v.get("hotspots", []) or []))
    return nums


def _matches(x_str: str, allowed: list[float]) -> bool:
    x = float(x_str)
    d = len(x_str.split(".")[1]) if "." in x_str else 0
    for a in allowed:
        if abs(round(a, d) - x) < 1e-9 or abs(a - x) <= max(1e-9, 0.0006 * abs(a)):
            return True
        # tolerate truncation (e.g. 0.2631 -> 0.263, 12.3499 -> 12.3)
        if d > 0 and abs(a - x) < 10 ** (-d):
            return True
    return False


def validate_and_sanitize_summary(summary: IncidentSummary | Mapping[str, Any],
                                  verified: Mapping[str, Any]) -> IncidentSummary:
    """Return a validated IncidentSummary or raise SummaryValidationError.

    Checks: schema; risk_level == verified risk_level; every number in the text exists in the
    verified observations; no confidence percentages; no definitive/unsupported claims.
    """
    try:
        s = summary if isinstance(summary, IncidentSummary) else IncidentSummary(**dict(summary))
    except Exception as e:  # pydantic ValidationError
        raise SummaryValidationError(f"schema: {e}") from e

    if s.risk_level != verified.get("risk_level"):
        raise SummaryValidationError(f"risk_level mismatch: summary={s.risk_level} verified={verified.get('risk_level')}")

    text = " \n ".join([s.event_type, s.affected_location, s.recommended_action, *s.supporting_observations])

    if _PCT_RE.search(text) or _CONF_RE.search(text):
        raise SummaryValidationError("fake confidence / percentage detected")

    for pat in _FORBIDDEN:
        for m in re.finditer(pat, text, re.I):
            before = text[max(0, m.start() - 30):m.start()]
            if _NEGATION.search(before):
                continue  # e.g. "not confirmed", "unconfirmed"
            raise SummaryValidationError(f"unsupported definitive claim: '{m.group(0)}'")

    allowed = _allowed_numbers(verified)
    stripped = _DATE_RE.sub(" ", text)
    for tok in _NUM_RE.findall(stripped):
        if not _matches(tok, allowed):
            raise SummaryValidationError(f"number {tok} not in verified observations")
    return s


# ----------------------------------------------------------------------------- template (tier 3)
def _event_type(v: Mapping[str, Any]) -> str:
    metrics = {r["metric"] for r in v.get("triggered_rules", [])}
    chl, tss, anom = "chla" in metrics, "tss" in metrics, bool({"anomaly", "spectral"} & metrics)
    if v["risk_level"] == "LOW" and not metrics:
        return "No significant water-quality incident (routine monitoring)"
    if chl and tss:
        return "Possible combined algal-bloom and turbidity event"
    if chl:
        return "Possible algal bloom / elevated chlorophyll-a"
    if tss:
        return "Possible elevated turbidity / suspended sediment"
    if anom:
        return "Spectral anomaly relative to lake history"
    return "Marginal water-quality signal under watch"


_ACTIONS = {
    "HIGH": "Prioritise a field inspection and laboratory sampling at the listed hotspot coordinates; "
            "treat satellite values as screening estimates until verified on site.",
    "MEDIUM": "Schedule a follow-up check on the next Sentinel-2 pass and consider targeted sampling "
              "if the signal persists; satellite values are screening estimates.",
    "LOW": "No immediate action required; continue routine satellite monitoring. "
           "Satellite values are screening estimates, not laboratory measurements.",
}


def template_summary(v: Mapping[str, Any]) -> IncidentSummary:
    obs: list[str] = []
    if v.get("pred_chla") is not None:
        obs.append(f"Predicted chlorophyll-a proxy: {float(v['pred_chla']):.2f} mg/m3")
    if v.get("pred_tss") is not None:
        obs.append(f"Predicted TSS proxy: {float(v['pred_tss']):.2f} mg/L")
    if v.get("anomaly_score") is not None:
        obs.append(f"Anomaly score: {float(v['anomaly_score']):.2f}")
    if v.get("ndti") is not None and v.get("ndci") is not None:
        obs.append(f"NDTI {float(v['ndti']):.3f}, NDCI {float(v['ndci']):.3f}")
    for r in v.get("triggered_rules", []):
        if len(obs) >= 4:
            break
        obs.append(r["message"])
    while len(obs) < 2:
        obs.append(f"Risk score {float(v['risk_score']):.1f} out of 100")
    hs = v.get("hotspots") or []
    if hs and len(obs) < 4:
        h = hs[0]
        obs.append(f"{len(hs)} hotspot(s); top hotspot at {h['lat']:.4f}, {h['lon']:.4f}")
    return IncidentSummary(event_type=_event_type(v), risk_level=v["risk_level"],
                           affected_location=str(v.get("name") or v.get("water_body_id")),
                           supporting_observations=obs[:4],
                           recommended_action=_ACTIONS[v["risk_level"]],
                           generated_by="deterministic_template")


# ----------------------------------------------------------------------------- prompts + LLM tiers
def build_prompt(v: Mapping[str, Any]) -> str:
    facts = {k: v.get(k) for k in ("name", "city", "date", "risk_level", "risk_score", "pred_chla", "pred_tss",
                                    "anomaly_score", "ndti", "ndci", "water_pixel_count")}
    facts["triggered_rules"] = [r["message"] for r in v.get("triggered_rules", [])]
    facts["hotspots"] = [{"lat": h["lat"], "lon": h["lon"], "severity": h.get("severity")} for h in (v.get("hotspots") or [])[:3]]
    return (
        "You summarise a satellite-derived water-quality screening result. Use ONLY the facts below. "
        "Do not change the risk level. Do not invent numbers. Do not state confidence or percentages. "
        "Do not claim causes are confirmed; use words like 'possible'. Values are satellite proxies, not lab measurements.\n"
        f"FACTS: {json.dumps(facts, default=str)}\n"
        'Return ONLY JSON with keys: "event_type" (string), "risk_level" (must equal '
        f'"{v["risk_level"]}"), "affected_location" (string), "supporting_observations" (list of 2-4 short strings '
        'quoting numbers exactly as given), "recommended_action" (string).'
    )


def _parse_json(text: str) -> dict:
    text = text.strip()
    text = re.sub(r"^```(?:json)?|```$", "", text, flags=re.M).strip()
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        raise SummaryValidationError("no JSON object in LLM output")
    return json.loads(m.group(0))


def _call_ollama(prompt: str) -> str:
    r = requests.post(f"{OLLAMA_URL}/api/generate", timeout=TIMEOUT_S,
                      json={"model": OLLAMA_MODEL, "prompt": prompt, "stream": False, "format": "json",
                            "options": {"temperature": 0.1}})
    r.raise_for_status()
    return r.json()["response"]


def _call_cloud(prompt: str) -> str:
    groq, gem = os.getenv("GROQ_API_KEY"), os.getenv("GEMINI_API_KEY")
    if groq:
        r = requests.post("https://api.groq.com/openai/v1/chat/completions", timeout=TIMEOUT_S,
                          headers={"Authorization": f"Bearer {groq}"},
                          json={"model": GROQ_MODEL, "temperature": 0.1,
                                "response_format": {"type": "json_object"},
                                "messages": [{"role": "user", "content": prompt}]})
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"]
    if gem:
        r = requests.post(f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent",
                          params={"key": gem}, timeout=TIMEOUT_S,
                          json={"contents": [{"parts": [{"text": prompt}]}],
                                "generationConfig": {"temperature": 0.1, "responseMimeType": "application/json"}})
        r.raise_for_status()
        return r.json()["candidates"][0]["content"]["parts"][0]["text"]
    raise RuntimeError("no cloud API key configured (GROQ_API_KEY / GEMINI_API_KEY)")


def generate_incident_summary_with_trace(verified: Mapping[str, Any], *, skip_tiers: tuple[str, ...] = (),
                                         ollama_fn=_call_ollama, cloud_fn=_call_cloud
                                         ) -> tuple[IncidentSummary, list[dict]]:
    """Run tiers in order. Returns (summary, trace). `verified` comes from the risk engine + data."""
    trace: list[dict] = []
    prompt = build_prompt(verified)
    for tier, fn in (("ollama", ollama_fn), ("cloud_api", cloud_fn)):
        if tier in skip_tiers:
            trace.append({"tier": tier, "status": "skipped"}); continue
        try:
            raw = _parse_json(fn(prompt))
            raw.pop("generated_by", None)
            s = validate_and_sanitize_summary({**raw, "generated_by": tier,
                                               "risk_level": raw.get("risk_level", verified["risk_level"])}, verified)
            trace.append({"tier": tier, "status": "ok"})
            return s, trace
        except Exception as e:  # network, JSON, schema or guardrail failure -> next tier
            trace.append({"tier": tier, "status": "failed", "reason": f"{type(e).__name__}: {str(e)[:160]}"})
    s = template_summary(verified)
    trace.append({"tier": "deterministic_template", "status": "ok"})
    return s, trace


def generate_incident_summary(verified: Mapping[str, Any], **kw) -> IncidentSummary:
    return generate_incident_summary_with_trace(verified, **kw)[0]
