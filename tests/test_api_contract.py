"""Contract tests against the dev stand-in backend (also runnable against Member A's backend via API_BASE_URL)."""
import pytest
from fastapi.testclient import TestClient
from backend.main import app

c = TestClient(app)
LAKES = {"bellandur", "hussain_sagar", "yamuna_okhla", "sukhna"}


def test_health():
    assert c.get("/api/health").json()["status"] == "ok"


def test_water_bodies_contract():
    wbs = c.get("/api/water-bodies").json()["water_bodies"]
    assert {w["id"] for w in wbs} == LAKES
    need = {"id", "name", "city", "center_lat", "center_lon", "bbox", "latest_observation_date", "latest_risk_level", "latest_risk_score", "active_anomalies"}
    assert all(need <= set(w) for w in wbs) and all(len(w["bbox"]) == 4 for w in wbs)


@pytest.mark.parametrize("lake", sorted(LAKES))
def test_analysis_schema(lake):
    a = c.get(f"/api/waterbodies/{lake}/analysis").json()
    assert {"risk", "hotspots", "incident_summary", "observation", "disclaimer", "bbox"} <= set(a)
    assert a["risk"]["level"] in ("LOW", "MEDIUM", "HIGH") and 0 <= a["risk"]["score"] <= 100
    assert a["incident_summary"]["risk_level"] == a["risk"]["level"]  # LLM never overrides the engine
    assert "not laboratory-confirmed" in a["disclaimer"].lower() or "not laboratory" in a["disclaimer"].lower()


def test_invalid_id_404():
    assert c.get("/api/waterbodies/nope/analysis").status_code == 404
    assert c.get("/api/waterbodies/nope/timeseries").status_code == 404
    assert c.post("/api/waterbodies/nope/refresh").status_code == 404


def test_timeseries_and_metrics_and_refresh():
    ts = c.get("/api/waterbodies/sukhna/timeseries").json()["observations"]
    assert len(ts) == 32 and ts == sorted(ts, key=lambda r: r["date"])
    m = c.get("/api/metrics").json()
    assert m["regression"] and m["anomaly"] and m["optimization"]
    assert c.post("/api/waterbodies/sukhna/refresh").json()["status"] in ("updated", "up_to_date")


def test_thresholds_reach_engine_and_summary_keeps_level():
    base = c.get("/api/waterbodies/bellandur/analysis").json()
    tight = c.get("/api/waterbodies/bellandur/analysis", params={"tss_high": 20, "chla_bloom": 20, "anomaly_z": 1}).json()
    assert tight["risk"]["score"] >= base["risk"]["score"]
    assert tight["risk"]["thresholds_used"]["tss"]["high"] == 20
    assert tight["incident_summary"]["risk_level"] == tight["risk"]["level"]
    assert c.get("/api/waterbodies/bellandur/analysis", params={"tss_high": -5}).status_code == 422
