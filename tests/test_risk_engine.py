import math
import pytest
from shared.risk_engine import (apply_overrides, compute_risk, load_thresholds,
                                spectral_variation, validate_thresholds)


def test_normal_conditions_low():
    r = compute_risk(pred_chla=3.0, pred_tss=10.0, anomaly_score=0.5, spectral_var=0.2)
    assert r.level == "LOW" and r.score == 0.0 and r.triggered_rules == []


def test_moderate_conditions_medium():
    # chla 30 (between 7.3 and 56), tss 75 (between 50 and 100), anomaly 3 (between 2 and 4)
    r = compute_risk(pred_chla=30.0, pred_tss=75.0, anomaly_score=3.0, spectral_var=0.0)
    assert r.level == "MEDIUM"
    assert 30 <= r.score < 60
    assert {x.severity for x in r.triggered_rules} == {"MODERATE"}
    assert {x.metric for x in r.triggered_rules} == {"chla", "tss", "anomaly"}


def test_severe_conditions_high():
    r = compute_risk(pred_chla=200.0, pred_tss=400.0, anomaly_score=9.0, spectral_var=6.0)
    assert r.level == "HIGH" and r.score == 100.0
    assert all(x.severity == "HIGH" for x in r.triggered_rules) and len(r.triggered_rules) == 4


def test_score_bounds_and_determinism():
    a = compute_risk(pred_chla=1e9, pred_tss=1e9, anomaly_score=1e9, spectral_var=1e9)
    b = compute_risk(pred_chla=1e9, pred_tss=1e9, anomaly_score=1e9, spectral_var=1e9)
    assert a.score == b.score == 100.0 and a.to_dict() == b.to_dict()
    z = compute_risk(pred_chla=0, pred_tss=0, anomaly_score=0, spectral_var=0)
    assert z.score == 0.0


def test_missing_values_trigger_nothing():
    r = compute_risk(pred_chla=None, pred_tss=float("nan"), anomaly_score=None)
    assert r.level == "LOW" and r.triggered_rules == []


def test_thresholds_change_without_code_change():
    base = compute_risk(pred_chla=10.0, pred_tss=80.0, anomaly_score=1.0)
    cfg = apply_overrides(load_thresholds(), tss_high=60.0)
    tight = compute_risk(pred_chla=10.0, pred_tss=80.0, anomaly_score=1.0, thresholds=cfg)
    assert tight.score > base.score
    assert any(r.rule_id == "TSS_HIGH" for r in tight.triggered_rules)
    assert not any(r.rule_id == "TSS_HIGH" for r in base.triggered_rules)


def test_override_keeps_watch_ratio_and_validates():
    cfg = apply_overrides(load_thresholds(), chla_bloom=100.0)
    assert math.isclose(cfg["metrics"]["chla"]["watch"] / cfg["metrics"]["chla"]["high"], 7.3 / 56.0)
    bad = load_thresholds(); bad["metrics"]["tss"]["watch"] = 500
    with pytest.raises(ValueError):
        validate_thresholds(bad)


def test_anomaly_slider_sets_watch_and_high():
    cfg = apply_overrides(load_thresholds(), anomaly_z=3.0)
    assert cfg["metrics"]["anomaly"]["watch"] == 3.0 and cfg["metrics"]["anomaly"]["high"] == 6.0


def test_spectral_variation_robust():
    hist = [0.10, 0.11, 0.09, 0.10, 0.12, 0.10]
    assert spectral_variation(0.10, None, hist, []) == 0.0
    assert spectral_variation(0.50, None, hist, []) > 4
    assert spectral_variation(0.5, 0.5, [0.1], [0.1]) == 0.0  # not enough history


def test_triggered_rule_explanations():
    r = compute_risk(pred_chla=100.0, pred_tss=10.0, anomaly_score=0.0)
    assert r.triggered_rules[0].rule_id == "CHLA_HIGH"
    assert "high threshold" in r.triggered_rules[0].message
