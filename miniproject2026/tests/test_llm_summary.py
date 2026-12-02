import pytest
from shared.llm_summary import (IncidentSummary, SummaryValidationError, generate_incident_summary_with_trace,
                                template_summary, validate_and_sanitize_summary)
from shared.risk_engine import compute_risk


def ctx(level_inputs):
    r = compute_risk(**level_inputs)
    return {"water_body_id": "bellandur", "name": "Bellandur Lake", "city": "Bengaluru", "date": "2026-11-23",
            "risk_level": r.level, "risk_score": r.score, "pred_chla": level_inputs["pred_chla"],
            "pred_tss": level_inputs["pred_tss"], "anomaly_score": level_inputs["anomaly_score"],
            "ndti": -0.1044, "ndci": 0.1478, "water_pixel_count": 5585,
            "triggered_rules": [x.__dict__ for x in r.triggered_rules],
            "hotspots": [{"lat": 12.9301, "lon": 77.6612, "severity": 0.83}]}


LOW = dict(pred_chla=3.0, pred_tss=10.0, anomaly_score=0.5, spectral_var=0.0)
MED = dict(pred_chla=30.0, pred_tss=75.0, anomaly_score=3.0, spectral_var=0.0)
HIGH = dict(pred_chla=120.5, pred_tss=210.2, anomaly_score=7.5, spectral_var=5.0)


def good(c, **over):
    d = {"event_type": "Possible algal bloom", "risk_level": c["risk_level"], "affected_location": "Bellandur Lake",
         "supporting_observations": [f"Predicted TSS proxy: {c['pred_tss']:.2f} mg/L", f"NDTI {c['ndti']}"],
         "recommended_action": "Schedule a field check at the hotspot coordinates.", "generated_by": "ollama"}
    d.update(over)
    return d


@pytest.mark.parametrize("inp,level", [(LOW, "LOW"), (MED, "MEDIUM"), (HIGH, "HIGH")])
def test_template_fallback_all_levels(inp, level):
    c = ctx(inp)
    s = template_summary(c)
    assert s.risk_level == level == c["risk_level"] and s.generated_by == "deterministic_template"
    assert 2 <= len(s.supporting_observations) <= 4
    validate_and_sanitize_summary(s, c)  # template output must pass its own validator


def test_validator_accepts_good_llm_output():
    c = ctx(HIGH)
    assert validate_and_sanitize_summary(good(c), c).generated_by == "ollama"


def test_validator_rejects_wrong_risk_level():
    c = ctx(HIGH)
    with pytest.raises(SummaryValidationError, match="risk_level"):
        validate_and_sanitize_summary(good(c, risk_level="LOW"), c)


@pytest.mark.parametrize("bad", ["Confirmed illegal dumping at the site.", "Laboratory confirmed contamination.",
                                 "Definitely caused by industrial effluent.", "Detection confidence 92 percent %"])
def test_validator_rejects_definitive_claims(bad):
    c = ctx(HIGH)
    with pytest.raises(SummaryValidationError):
        validate_and_sanitize_summary(good(c, recommended_action=bad + " Inspect soon."), c)


def test_validator_allows_negated_claims():
    c = ctx(HIGH)
    validate_and_sanitize_summary(good(c, recommended_action="Cause is not confirmed; verify on site."), c)


def test_validator_rejects_hallucinated_numbers():
    c = ctx(HIGH)
    with pytest.raises(SummaryValidationError, match="not in verified"):
        validate_and_sanitize_summary(good(c, supporting_observations=["Predicted TSS proxy: 999.90 mg/L", "NDTI -0.1044"]), c)


def test_validator_ignores_dates_and_identifiers():
    c = ctx(HIGH)
    validate_and_sanitize_summary(good(c, supporting_observations=["Sentinel-2 pass on 2026-11-23 (B04/B03)", f"NDCI {c['ndci']}"]), c)


def test_tier_fallback_chain():
    c = ctx(HIGH)
    boom = lambda p: (_ for _ in ()).throw(ConnectionError("down"))
    s, trace = generate_incident_summary_with_trace(c, ollama_fn=boom, cloud_fn=boom)
    assert s.generated_by == "deterministic_template" and [t["status"] for t in trace] == ["failed", "failed", "ok"]
    import json
    ok = lambda p: json.dumps({k: v for k, v in good(c).items() if k != "generated_by"})
    s2, _ = generate_incident_summary_with_trace(c, ollama_fn=ok, cloud_fn=boom)
    assert s2.generated_by == "ollama"
    s3, tr3 = generate_incident_summary_with_trace(c, ollama_fn=boom, cloud_fn=ok)
    assert s3.generated_by == "cloud_api"


def test_llm_output_changing_risk_is_rejected_and_falls_back():
    import json
    c = ctx(HIGH)
    liar = lambda p: json.dumps({**{k: v for k, v in good(c).items() if k != "generated_by"}, "risk_level": "LOW"})
    s, trace = generate_incident_summary_with_trace(c, ollama_fn=liar, cloud_fn=liar)
    assert s.risk_level == "HIGH" and s.generated_by == "deterministic_template"
    assert "risk_level mismatch" in trace[0]["reason"]
